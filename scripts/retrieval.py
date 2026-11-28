"""Hybrid retrieval over the knowledge base.

    dense (bge-m3, Chroma cosine)             ─┐
                                               ├─ RRF fusion ─ merge adjacent parts ─ per-paper cap ─ top-k
    sparse (BM25, SQLite FTS5 keyword index)  ─┘

BM25 catches exact names (benchmarks, models, metrics, acronyms) that dense
embeddings blur; dense catches paraphrases. Paper-level search uses the
summaries collection. Everything returns ``Source`` objects carrying what a
citation needs (title, year, section, pages, PDF path).
"""

from __future__ import annotations

import os
import json
import logging
import re
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

from .doc_structure import EXCLUDED_ROLES, collect_artifacts, compact_table_markdown, section_paths, section_roles

from chromadb.errors import NotFoundError

from kb.paths import here
from .keyword_index import get_index, tokenize  # noqa: F401  (tokenize is re-exported)
from .vectorstore import (
    DEFAULT_CHROMA_DIR,
    DEFAULT_COLLECTION,
    DEFAULT_SUMMARY_COLLECTION,
    check_embedding_space,
    embed_query,
    get_client,
)

RRF_K = 60
# A retrieved fragment is replaced by its whole section up to this size.
SECTION_CHARS = int(os.getenv('RAG_SECTION_CHARS', 6000))
SUMMARY_KIND_PREFERENCE = ('structured_full', 'technical', 'narrative', 'brief', 'bullet_points', 'layman')
_PREFIX = re.compile(r'^Paper: .*?\n(?:Section: .*?\n)?(?:Table: .*?\n)?\n', re.S)


@dataclass
class Source:
    doc_id: str
    title: str
    text: str
    section: str = ''
    pages: List[int] = field(default_factory=list)
    year: Optional[int] = None
    authors: str = ''
    type: str = 'chunk'
    section_role: str = ''
    parent_chunk_id: str = ''
    record_id: str = ''
    pdf_path: str = ''
    article_path: str = ''
    score: float = 0.0
    n: int = 0
    parts: List[int] = field(default_factory=list)

    @property
    def page_label(self) -> str:
        if not self.pages:
            return ''
        pages = sorted(set(self.pages))
        return f'p. {pages[0]}' if len(pages) == 1 else f'pp. {pages[0]}-{pages[-1]}'

    def citation(self) -> str:
        year = f' ({self.year})' if self.year else ''
        bits = [f'{self.title}{year}', self.section, self.page_label]
        return ' — '.join(b for b in bits if b)

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data['citation'] = self.citation()
        # legacy keys used by the web UI
        data['document'] = self.doc_id
        return data


@dataclass
class PaperHit:
    doc_id: str
    title: str
    year: Optional[int]
    gist: str
    score: float
    kinds: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _source_from(record_id: str, document: str, meta: Dict[str, Any], score: float = 0.0) -> Source:
    try:
        pages = json.loads(meta.get('pages') or '[]')
    except (TypeError, json.JSONDecodeError):
        pages = []
    doc_id = meta.get('doc_id') or meta.get('document') or ''
    return Source(
        doc_id=doc_id,
        title=meta.get('paper_title') or doc_id,
        text=_PREFIX.sub('', document or '', count=1).strip(),
        section=meta.get('section', ''),
        pages=[int(p) for p in pages if isinstance(p, (int, float))],
        year=meta.get('year'),
        authors=meta.get('authors', ''),
        type=meta.get('type', 'chunk'),
        section_role=meta.get('section_role', ''),
        parent_chunk_id=meta.get('parent_chunk_id') or meta.get('source_id', ''),
        record_id=record_id,
        pdf_path=here(meta.get('pdf_path') or meta.get('source', '')),
        article_path=here(meta.get('article_path', '')),
        score=score,
        parts=[int(meta.get('chunk_part') or 0)],
    )


def _merge_overlapping(a: str, b: str, max_overlap: int = 400) -> str:
    """Join consecutive chunk parts, removing the splitter's overlap."""
    for size in range(min(max_overlap, len(a), len(b)), 9, -1):
        if a.endswith(b[:size]):
            return a + b[size:]
    return a + '\n' + b


def build_where(filters: Optional[Dict[str, Any]], exclude_doc_ids: Iterable[str] = ()) -> Optional[Dict[str, Any]]:
    """Chroma ``where`` from {doc_ids, roles, exclude_roles, types, year_min, year_max};
    ``exclude_doc_ids`` (papers in the trash) are always left out."""
    filters = filters or {}
    clauses: List[Dict[str, Any]] = []
    exclude = sorted(exclude_doc_ids)
    if exclude:
        clauses.append({'doc_id': {'$nin': exclude}})
    if filters.get('doc_ids'):
        clauses.append({'doc_id': {'$in': list(filters['doc_ids'])}})
    if filters.get('roles'):
        clauses.append({'section_role': {'$in': list(filters['roles'])}})
    if filters.get('exclude_roles'):
        clauses.append({'section_role': {'$nin': list(filters['exclude_roles'])}})
    if filters.get('types'):
        clauses.append({'type': {'$in': list(filters['types'])}})
    if filters.get('year_min'):
        clauses.append({'year': {'$gte': int(filters['year_min'])}})
    if filters.get('year_max'):
        clauses.append({'year': {'$lte': int(filters['year_max'])}})
    if not clauses:
        return None
    return clauses[0] if len(clauses) == 1 else {'$and': clauses}


def _matches(meta: Dict[str, Any], filters: Optional[Dict[str, Any]]) -> bool:
    if not filters:
        return True
    if filters.get('doc_ids') and meta.get('doc_id') not in filters['doc_ids']:
        return False
    if filters.get('roles') and meta.get('section_role') not in filters['roles']:
        return False
    if filters.get('exclude_roles') and meta.get('section_role') in filters['exclude_roles']:
        return False
    if filters.get('types') and meta.get('type') not in filters['types']:
        return False
    year = meta.get('year')
    if filters.get('year_min') and (not year or year < int(filters['year_min'])):
        return False
    if filters.get('year_max') and (not year or year > int(filters['year_max'])):
        return False
    return True


class Retriever:
    def __init__(
        self,
        collection: str = DEFAULT_COLLECTION,
        summary_collection: str = DEFAULT_SUMMARY_COLLECTION,
        chroma_dir: str = DEFAULT_CHROMA_DIR,
    ):
        self.collection_name = collection
        self.summary_collection_name = summary_collection
        self.chroma_dir = chroma_dir
        self._lock = threading.Lock()
        self._index_ready = False
        self._sections_cache: Dict[str, List[Source]] = {}
        self._paper_meta_cache: Dict[str, Dict[str, Any]] = {}

    # -- collections -----------------------------------------------------

    @property
    def collection(self):
        try:
            return get_client(self.chroma_dir).get_collection(self.collection_name)
        except NotFoundError:
            # A fresh install has no papers yet: an empty (cosine) collection
            # instead of a 500 on the Library page; ingestion fills it.
            from .vectorstore import get_collection

            return get_collection(self.collection_name, self.chroma_dir)

    def summary_collection(self):
        try:
            return get_client(self.chroma_dir).get_collection(self.summary_collection_name)
        except Exception:
            return None

    # -- keyword index (SQLite FTS5, next to the Chroma store) -----------

    @property
    def index(self):
        return get_index(self.chroma_dir)

    def _ensure_index(self) -> None:
        """Reconcile the keyword index with Chroma once per retriever: only
        records added or removed outside ``store_in_chroma`` are touched."""
        if self._index_ready:
            return
        with self._lock:
            if not self._index_ready:
                self.index.sync(self.collection_name, self.collection)
                self._index_ready = True

    @staticmethod
    def trashed() -> set:
        """Papers in the trash: hidden from every search and listing."""
        try:
            from kb.catalog import get_catalog

            return get_catalog().trashed_ids()
        except Exception:
            return set()

    # -- search ----------------------------------------------------------

    def _dense(self, query: str, n: int, where: Optional[dict]) -> List[Source]:
        if time.monotonic() < _dense_down_until[0]:
            raise RuntimeError('embedding server unavailable (retrying shortly)')
        collection = self.collection
        check_embedding_space(collection)
        result = collection.query(
            query_embeddings=[embed_query(query)], n_results=n, where=where,
            include=['documents', 'metadatas', 'distances'],
        )
        return [
            _source_from(rid, doc, meta, score=1.0 - dist)
            for rid, doc, meta, dist in zip(result['ids'][0], result['documents'][0], result['metadatas'][0], result['distances'][0])
        ]

    def _sparse(self, query: str, n: int, filters: Optional[dict]) -> List[Source]:
        self._ensure_index()
        doc_ids = list(filters['doc_ids']) if filters and filters.get('doc_ids') else None
        # Other filters are checked on the metadata, so the query is only capped without them.
        only_docs = not filters or {key for key, value in filters.items() if value} <= {'doc_ids'}
        hits: List[Source] = []
        for record_id, document, meta, score in self.index.search(
                self.collection_name, query, limit=n if only_docs else None, doc_ids=doc_ids,
                exclude_doc_ids=self.trashed()):
            if len(hits) >= n:
                break
            if score > 0 and _matches(meta, filters):
                hits.append(_source_from(record_id, document, meta, float(score)))
        return hits

    def search(
        self,
        query: str,
        k: int = 8,
        filters: Optional[Dict[str, Any]] = None,
        hybrid: bool = True,
        candidates: int = 40,
        per_paper: int = 3,
        expand: bool = False,
    ) -> List[Source]:
        """Top-k sources for ``query``; numbered 1..k in ``Source.n``."""
        where = build_where(filters, self.trashed())
        ranked_lists = []
        try:
            ranked_lists.append(self._dense(query, candidates, where))
        except Exception as exc:
            # The embedding server (Ollama) is down or failing: answer from the
            # keyword index rather than not at all.
            _warn_dense_unavailable(exc)
            hybrid = True
        if hybrid:
            ranked_lists.append(self._sparse(query, candidates, filters))

        fused: Dict[str, Source] = {}
        for ranked in ranked_lists:
            for rank, source in enumerate(ranked):
                entry = fused.setdefault(source.record_id, source)
                if entry is not source:
                    entry.score += 1.0 / (RRF_K + rank + 1)
                else:
                    entry.score = 1.0 / (RRF_K + rank + 1)
        ordered = sorted(fused.values(), key=lambda s: s.score, reverse=True)

        explicit = self._explicit_table_hits(query, filters)
        if explicit:
            pinned = {h.record_id for h in explicit}
            ordered = explicit + [s for s in ordered if s.record_id not in pinned]
        merged = self._merge_adjacent(ordered)
        results: List[Source] = []
        per_doc: Dict[str, int] = {}
        for source in merged:
            if per_doc.get(source.doc_id, 0) >= per_paper:
                continue
            per_doc[source.doc_id] = per_doc.get(source.doc_id, 0) + 1
            results.append(source)
            if len(results) >= k:
                break
        if expand:
            for source in results:
                self._expand(source)
        for n, source in enumerate(results, start=1):
            source.n = n
        return results

    def _explicit_table_hits(self, query: str, filters: Optional[Dict[str, Any]]) -> List[Source]:
        """Table records named in the question ("Table 2", "Tab. 3").

        Only applied when the search is scoped to specific papers: "Table 1"
        is ambiguous across the whole corpus. Numbers are too short for BM25
        and too weak for embeddings, so they are matched on the caption.
        """
        numbers = re.findall(r'\b(?:table|tab\.)\s*([0-9]+|[A-Z]\.?[0-9]+)', query, re.I)
        if not numbers or not filters or not filters.get('doc_ids'):
            return []
        self._ensure_index()
        wanted = {n.upper() for n in numbers}
        hits: List[Source] = []
        for rid, doc, meta in self.index.records(self.collection_name, list(filters['doc_ids']), type='table'):
            if not _matches(meta, filters):
                continue
            caption = re.match(r'\s*(?:table|tab\.)\s*([0-9]+|[A-Z]\.?[0-9]+)', meta.get('section_title', ''), re.I)
            if caption and caption.group(1).upper() in wanted:
                hits.append(_source_from(rid, doc, meta, score=1.0))
        return hits

    @staticmethod
    def _merge_adjacent(ordered: List[Source]) -> List[Source]:
        """Fold neighbouring parts of the same section into the best-ranked one."""
        groups: Dict[tuple, Source] = {}
        out: List[Source] = []
        for source in ordered:
            key = (source.doc_id, source.parent_chunk_id)
            head = groups.get(key)
            if head is None or source.type != 'chunk':
                groups.setdefault(key, source)
                out.append(source)
                continue
            if any(abs(p - q) == 1 for p in source.parts for q in head.parts):
                first, second = (head, source) if min(head.parts) < min(source.parts) else (source, head)
                head.text = _merge_overlapping(first.text, second.text)
                head.parts = sorted(set(head.parts + source.parts))
                head.pages = sorted(set(head.pages + source.pages))
                head.score += source.score * 0.5
            else:
                out.append(source)
        return out

    def _expand(self, source: Source, max_chars: int = SECTION_CHARS) -> None:
        """Replace a fragment by its whole article section (up to max_chars)."""
        if source.type != 'chunk':
            return
        for section in self.paper_sections(source.doc_id):
            if section.parent_chunk_id == source.parent_chunk_id and section.type == 'section':
                if len(source.text) < len(section.text) <= max_chars:
                    source.text = section.text
                return

    # -- full article text -------------------------------------------------

    def _paper_meta(self, doc_id: str) -> Dict[str, Any]:
        if doc_id not in self._paper_meta_cache:
            self._ensure_index()
            meta = self.index.paper_meta(self.collection_name, doc_id)
            if not meta:
                return {}
            # Records may hold paths of another copy of the project.
            meta = {**meta, **{k: here(meta[k]) for k in ('article_path', 'pdf_path', 'source') if meta.get(k)}}
            self._paper_meta_cache[doc_id] = meta
        return self._paper_meta_cache[doc_id]

    def paper_meta(self, doc_id: str) -> Dict[str, Any]:
        """Paper-level metadata (title, year, pdf_path, article_path) or {} if unknown."""
        return self._paper_meta(doc_id)

    def paper_sections(self, doc_id: str) -> List[Source]:
        """The whole article as citable units, in reading order: every body /
        abstract / appendix section (full text) followed by its tables.
        References, checklists and acknowledgements are left out."""
        if doc_id in self._sections_cache:
            return self._sections_cache[doc_id]
        meta = self._paper_meta(doc_id)
        sections: List[Source] = []
        document_path = Path(meta.get('article_path') or '')
        if document_path.is_file():
            document = json.loads(document_path.read_text(encoding='utf-8'))
            article_dir = document_path.parent.parent
            chunks_file = article_dir / 'extracted' / 'chunks.json'
            raw = json.loads(chunks_file.read_text(encoding='utf-8')) if chunks_file.exists() else []
            chunks = []
            for index, chunk in enumerate(document.get('chunks', [])):
                text = str(raw[index].get('text', '')).strip() if index < len(raw) else ''
                chunks.append({**chunk, 'text': text})
            if chunks and not all(c.get('path') and c.get('role') for c in chunks):
                for chunk, crumb, role in zip(chunks, section_paths(chunks), section_roles(chunks)):
                    chunk['path'], chunk['role'] = chunk.get('path') or crumb, chunk.get('role') or role
            artifacts = collect_artifacts(document, chunks, paths=[c['path'] for c in chunks],
                                          roles=[c['role'] for c in chunks])
            tables_by_id = {t['id']: t for t in artifacts['tables']}
            common = dict(
                doc_id=doc_id, title=meta.get('paper_title') or doc_id, year=meta.get('year'),
                authors=meta.get('authors', ''), pdf_path=meta.get('pdf_path') or meta.get('source', ''),
                article_path=str(document_path),
            )
            for chunk in chunks:
                if chunk['role'] in EXCLUDED_ROLES:
                    continue
                if chunk['text']:
                    sections.append(Source(
                        text=chunk['text'], section=chunk['path'], pages=list(chunk.get('pages') or []),
                        type='section', section_role=chunk['role'], parent_chunk_id=chunk.get('id', ''),
                        record_id=f"{doc_id}::{chunk.get('id', '')}", **common,
                    ))
                for table_id in chunk.get('tables', []):
                    table = tables_by_id.get(table_id)
                    if not table or not (table['caption'] or table['markdown']):
                        continue
                    body = compact_table_markdown(table['markdown'], max_chars=6000)
                    sections.append(Source(
                        text=f"{table['caption']}\n\n{body}".strip(), section=table['section'] or chunk['path'],
                        pages=list(table.get('pages') or []), type='table', section_role=chunk['role'],
                        parent_chunk_id=table_id, record_id=f'{doc_id}::{table_id}', **common,
                    ))
        self._sections_cache[doc_id] = sections
        return sections

    def paper_outline(self, doc_id: str) -> str:
        """Section list of an article (for the agent to pick what to read)."""
        lines = []
        for source in self.paper_sections(doc_id):
            if source.type == 'section':
                lines.append(f'- {source.section} ({source.page_label or "n.p."}, {len(source.text):,} chars)')
        return '\n'.join(lines)

    def full_text_context(self, query: str, doc_ids: Sequence[str], max_chars: int,
                          hybrid: bool = True) -> List[Source]:
        """Full article text of the given papers, numbered in reading order.

        Everything is sent when it fits in ``max_chars``. Otherwise abstracts
        are kept, then whole sections/tables in order of relevance to the
        question (hybrid retrieval restricted to these papers) until the
        budget is used; the selection is re-sorted into reading order.
        """
        units = [s for doc_id in doc_ids for s in self.paper_sections(doc_id)]
        if not units:
            return []
        total = sum(len(s.text) for s in units)
        if total > max_chars:
            hits = self.search(query, k=60, filters={'doc_ids': list(doc_ids)}, hybrid=hybrid,
                               per_paper=60, candidates=80)
            rank = {}
            for position, hit in enumerate(hits):
                rank.setdefault((hit.doc_id, hit.parent_chunk_id), position)
            order = sorted(
                range(len(units)),
                key=lambda i: (units[i].section_role != 'abstract',
                               rank.get((units[i].doc_id, units[i].parent_chunk_id), 10_000), i),
            )
            chosen, used = set(), 0
            for i in order:
                size = len(units[i].text)
                if used + size > max_chars:
                    if rank.get((units[i].doc_id, units[i].parent_chunk_id)) is None:
                        break  # remaining units are unrelated to the question
                    continue
                chosen.add(i)
                used += size
            units = [units[i] for i in sorted(chosen)]
        selected = [Source(**{**asdict(s), 'n': 0}) for s in units]
        for n, source in enumerate(selected, start=1):
            source.n = n
        return selected

    # -- paper level -----------------------------------------------------

    def _paper_rows(self) -> Dict[str, Dict[str, Any]]:
        """doc_id -> {doc_id, title, year, authors} for every paper not in the trash."""
        self._ensure_index()
        trashed = self.trashed()
        return {doc_id: {'doc_id': doc_id, 'title': meta.get('paper_title') or doc_id,
                         'year': meta.get('year'), 'authors': meta.get('authors', '')}
                for doc_id, meta in self.index.papers(self.collection_name).items()
                if doc_id and doc_id not in trashed}

    def list_papers(self) -> List[Dict[str, Any]]:
        papers = self._paper_rows()
        # Summary availability is shown in the UI for browsing only; answers
        # never use summaries.
        summaries = self.summary_collection()
        if summaries is not None:
            for meta in summaries.get(include=['metadatas'])['metadatas']:
                paper = papers.get(meta.get('doc_id') or meta.get('document'))
                if paper is not None:
                    paper.setdefault('summary_kinds', []).append(meta.get('kind'))
        return sorted(papers.values(), key=lambda p: str(p['title']).lower())

    def resolve_papers(self, name: str) -> List[str]:
        """doc_ids matching an id, a title fragment or a glob-free substring."""
        needle = name.strip().lower()
        papers = list(self._paper_rows().values())
        exact = [p['doc_id'] for p in papers if p['doc_id'].lower() == needle]
        if exact:
            return exact
        return [p['doc_id'] for p in papers if needle in p['doc_id'].lower() or needle in str(p['title']).lower()]

    def search_papers(self, query: str, k: int = 8) -> List[PaperHit]:
        """Rank papers from their article text only (no generated summaries):
        each paper scores the RRF of its three best-ranked passages."""
        hits = self.search(query, k=80, per_paper=80, candidates=100)
        scores: Dict[str, float] = {}
        seen: Dict[str, int] = {}
        best: Dict[str, Source] = {}
        for rank, source in enumerate(hits, start=1):
            if seen.get(source.doc_id, 0) >= 3:
                continue
            seen[source.doc_id] = seen.get(source.doc_id, 0) + 1
            scores[source.doc_id] = scores.get(source.doc_id, 0) + 1.0 / (RRF_K + rank)
            best.setdefault(source.doc_id, source)
        ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)[:k]
        results = []
        for doc_id, score in ranked:
            abstract = next((s.text for s in self.paper_sections(doc_id) if s.section_role == 'abstract'), '')
            source = best[doc_id]
            results.append(PaperHit(doc_id=doc_id, title=source.title, year=source.year,
                                    gist=(abstract or source.text)[:300], score=round(score, 4)))
        return results

    def get_summary(self, paper: str, kind: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """Stored generated summary of a paper, for browsing in the UI/CLI only.
        RAG answers never use it: they are grounded in the article text."""
        summaries = self.summary_collection()
        if summaries is None:
            return None
        doc_ids = self.resolve_papers(paper) or [paper]
        result = summaries.get(where={'doc_id': {'$in': doc_ids[:5]}}, include=['metadatas', 'documents'])
        if not result['ids']:
            return None
        available = {meta.get('kind'): (meta, doc) for meta, doc in zip(result['metadatas'], result['documents'])}
        order = [kind] if kind else list(SUMMARY_KIND_PREFERENCE)
        for wanted in order + list(available):
            if wanted in available:
                meta, doc = available[wanted]
                return {
                    'doc_id': meta.get('doc_id'),
                    'title': meta.get('paper_title'),
                    'year': meta.get('year'),
                    'kind': wanted,
                    'available_kinds': sorted(k for k in available if k),
                    'text': _PREFIX.sub('', doc or '', count=1).strip(),
                    'structured': json.loads(meta.get('structured_json') or '{}'),
                    'key_table_ids': json.loads(meta.get('key_table_ids') or '[]'),
                    'key_figure_ids': json.loads(meta.get('key_figure_ids') or '[]'),
                    'article_path': meta.get('article_path', ''),
                }
        return None


def format_context(sources: Sequence[Source], max_chars: int = 24000) -> str:
    """Numbered context blocks for the LLM prompt."""
    blocks: List[str] = []
    used = 0
    for source in sources:
        kind = 'Table' if source.type == 'table' else 'Excerpt'
        block = f'[{source.n}] {source.citation()}\n{kind}:\n{source.text}'
        if used + len(block) > max_chars and blocks:
            break
        blocks.append(block)
        used += len(block)
    return '\n\n---\n\n'.join(blocks)


_RETRIEVERS: Dict[tuple, Retriever] = {}


def get_retriever(collection: str = DEFAULT_COLLECTION, summary_collection: str = DEFAULT_SUMMARY_COLLECTION,
                  chroma_dir: str = DEFAULT_CHROMA_DIR) -> Retriever:
    key = (collection, summary_collection, str(chroma_dir))
    if key not in _RETRIEVERS:
        _RETRIEVERS[key] = Retriever(collection, summary_collection, chroma_dir)
    return _RETRIEVERS[key]


def reset_retrievers() -> None:
    """Drop the cached retrievers (BM25 index, paper list), e.g. after new
    papers were ingested; the next ``get_retriever`` rebuilds them."""
    _RETRIEVERS.clear()


_dense_down_until = [0.0]  # after a failure, skip semantic search for a short while


def _warn_dense_unavailable(exc: Exception) -> None:
    if time.monotonic() >= _dense_down_until[0]:
        logging.getLogger(__name__).warning(
            'Semantic search unavailable (%s: %s); using keyword search only. Is Ollama running?',
            type(exc).__name__, str(exc)[:160])
        _dense_down_until[0] = time.monotonic() + 30


def iter_citations(text: str) -> Iterable[int]:
    for match in re.finditer(r'\[(\d+(?:\s*[,;–-]\s*\d+)*)\]', text):
        for part in re.split(r'\s*[,;]\s*', match.group(1)):
            if re.match(r'^\d+\s*[–-]\s*\d+$', part):
                lo, hi = (int(x) for x in re.split(r'\s*[–-]\s*', part))
                yield from range(lo, hi + 1)
            elif part.strip().isdigit():
                yield int(part)

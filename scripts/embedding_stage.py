"""Chunk, embed and index one parsed document; optionally summarize it.

Input is ``output/<source>/<doc>/processed/document.json`` written by
pdf_parser. Records go to the chunk collection (cosine space) with paper-level
metadata so retrieval can filter and cite; summaries are delegated to
``summarization``.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import logging
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests  # noqa: F401  (kept for tests that patch embedding_stage.requests)
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .doc_structure import (
    EXCLUDED_ROLES,
    collect_artifacts,
    compact_table_markdown,
    extract_paper_metadata,
    load_metadata_overrides,
    merge_metadata,
    metadata_from_summary,
    pdf_sha256,
    section_paths,
    section_roles,
    structure_signature,
)
from kb.paths import here
from .keyword_index import get_index as get_keyword_index
from .providers import is_local, parse_model_ref
from .pipeline_log import Ansi, log_pipeline_event, setup_ingestion_logging, style  # noqa: F401
from . import model_catalog
from .summarization import (  # noqa: F401  (re-exported for pdf_parser / CLI)
    DEFAULT_SUMMARY_ARCHITECTURE,
    DEFAULT_SUMMARY_KIND,
    OLLAMA_BASE_URL,
    OPENROUTER_BASE_URL,
    SUMMARIZATION_MODEL_NAME,
    SUMMARY_ARCHITECTURES,
    SUMMARY_KIND_REGISTRY,
    SUMMARY_MAP_CHUNK_OVERLAP,
    SUMMARY_MAP_CHUNK_SIZE,
    SUMMARY_NUM_CTX,
    SUMMARY_PROVIDER,
    SUMMARY_TIMEOUT_SECONDS,
    DailyQuotaExceeded,
    choose_summary_architecture,
    _resolve_summary_base_url,
    available_summary_kinds,
    describe_key_figures,
    export_summary_markdown,
    load_summary_json,
    save_summary_json,
    store_summary_in_chroma,
    summarize_document_full_context,
    summarize_document_map_reduce,
    summary_already_done,
    unload_ollama_model,
    write_summary_status,
)
from .vectorstore import (  # noqa: F401
    DEFAULT_BATCH_SIZE,
    DEFAULT_CHROMA_DIR,
    DEFAULT_COLLECTION,
    DEFAULT_SUMMARY_COLLECTION,
    EMBED_MODEL as MODEL_NAME,
    OLLAMA_EMBED_URL,
    embedding_signature,
    encode_embeddings,
    get_collection,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
logger = logging.getLogger(__name__)

# ~1200 chars (~300 tokens) per chunk: large enough to hold a complete
# argument or result paragraph, small enough for bge-m3 batches on a 4GB GPU.
DEFAULT_CHUNK_SIZE = int(os.environ.get('EMBED_CHUNK_SIZE', 1200))
DEFAULT_CHUNK_OVERLAP = int(os.environ.get('EMBED_CHUNK_OVERLAP', 150))
TABLE_EMBED_MAX_CHARS = int(os.environ.get('TABLE_EMBED_MAX_CHARS', 2000))


def banner(document_path: str, model: str, chunk_size: int, chunk_overlap: int) -> None:
    width = 76
    print(style("╔" + "═" * (width - 2) + "╗", Ansi.CYAN))
    print(style("║" + " Document Embedding Pipeline ".center(width - 2) + "║", Ansi.CYAN, Ansi.BOLD))
    print(style("╠" + "═" * (width - 2) + "╣", Ansi.CYAN))
    for line in (
        f" document: {document_path}",
        f" model: {model}  |  chunk_size: {chunk_size}  |  chunk_overlap: {chunk_overlap}",
    ):
        print(style("║" + line[: width - 2].ljust(width - 2) + "║", Ansi.CYAN))
    print(style("╚" + "═" * (width - 2) + "╝", Ansi.CYAN))


# ----------------------------------------------------------------------
# Document loading (everything read once, then cached on the dict)
# ----------------------------------------------------------------------
# No module-level state: the web UI loads documents from several threads at
# once, and a shared "current document" made one request resolve chunk texts
# against another paper's chunks.json (IndexError).


def _json_pointer_get(data: Any, pointer: str) -> Any:
    if pointer in ('', '/'):
        return data
    current = data
    for raw_part in pointer.lstrip('/').split('/'):
        part = raw_part.replace('~1', '/').replace('~0', '~')
        current = current[int(part)] if isinstance(current, list) else current[part]
    return current


def resolve_text(text_ref: dict, base_dir: Path, cache: Optional[Dict[Path, Any]] = None) -> str:
    """Resolve a chunk's text from its JSON-pointer reference. Relative files
    resolve against ``base_dir`` (the article folder); ``cache`` avoids
    re-reading the same file for every chunk of one document."""
    ref_file = text_ref.get('file')
    if not ref_file:
        return ''
    ref_path = Path(ref_file)
    if not ref_path.is_absolute():
        ref_path = Path(base_dir) / ref_path
    cache = {} if cache is None else cache
    if ref_path not in cache:
        cache[ref_path] = json.loads(ref_path.read_text(encoding='utf-8'))
    value = _json_pointer_get(cache[ref_path], text_ref.get('json_pointer', ''))
    return str(value or '').strip()


def compute_document_content_hash(document: dict) -> str:
    """Content identity: the stored PDF hash, else the PDF bytes, else the text."""
    if document.get('content_hash'):
        return document['content_hash']
    local_path = document.get('local_path') or document.get('source')
    if local_path and Path(local_path).exists() and str(local_path).lower().endswith('.pdf'):
        return pdf_sha256(local_path)
    basis = f"{document.get('title', '')}\n\n" + '\n\n'.join(c.get('text', '') for c in document.get('_chunks', []))
    return hashlib.sha256(basis.encode('utf-8', errors='replace')).hexdigest()


def load_document(path: str) -> dict:
    """Load document.json and attach everything later stages need:

    ``_chunks`` (text + breadcrumb path + role), ``_article_md``,
    ``_artifacts`` (tables/figures with captions), ``_metadata`` (title,
    authors, year...: heuristics < stored summary < manual overrides),
    ``_doc_id`` and ``_content_hash``.
    """
    document_path = Path(path).expanduser().resolve()
    document = json.loads(document_path.read_text(encoding='utf-8'))
    # The paper's folder is where this document.json is (processed/..). The
    # stored absolute paths.article_dir is ignored: in a copied or moved
    # project it points at the other copy, and stages would write there.
    article_dir = document_path.parent.parent
    for key in ('local_path', 'source'):
        if document.get(key):
            document[key] = here(document[key])
    json_cache: Dict[Path, Any] = {}

    document['_document_path'] = str(document_path)
    document['_article_dir'] = str(article_dir)
    doc_id = document.get('doc_id') or article_dir.name
    document['_doc_id'] = doc_id

    chunks: List[Dict[str, Any]] = []
    for chunk in document.get('chunks', []):
        chunks.append({
            'id': chunk.get('id', ''),
            'title': chunk.get('title', ''),
            'text': resolve_text(chunk.get('text_ref', {}), article_dir, json_cache),
            'pages': chunk.get('pages', []),
            'tables': chunk.get('tables', []),
            'figures': chunk.get('figures', []),
            'path': chunk.get('path'),
            'role': chunk.get('role'),
        })
    if chunks and not all(c['path'] and c['role'] for c in chunks):
        for chunk, crumb, role in zip(chunks, section_paths(chunks), section_roles(chunks)):
            chunk['path'] = chunk['path'] or crumb
            chunk['role'] = chunk['role'] or role
    document['_chunks'] = chunks

    md_rel = document.get('paths', {}).get('article_md', 'extracted/article.md')
    md_path = article_dir / md_rel
    document['_article_md'] = md_path.read_text(encoding='utf-8') if md_path.exists() else ''
    document['_artifacts'] = collect_artifacts(
        document, chunks, document['_article_md'],
        paths=[c['path'] for c in chunks], roles=[c['role'] for c in chunks],
    )

    heuristic = extract_paper_metadata(doc_id, chunks, document['_article_md'])
    from_summary = {}
    for kind in ('structured_full', 'technical'):
        stored = load_summary_json(document_path.parent / 'summaries', kind)
        if stored and stored.get('structured'):
            from_summary = metadata_from_summary(stored['structured'])
            break
    override = load_metadata_overrides().get(doc_id, {})
    document['_metadata'] = merge_metadata(heuristic, document.get('metadata'), from_summary, override)
    document['_content_hash'] = compute_document_content_hash(document)
    return document


# ----------------------------------------------------------------------
# Chunking
# ----------------------------------------------------------------------


def split_markdown_text(text: str, chunk_size: int = DEFAULT_CHUNK_SIZE, chunk_overlap: int = DEFAULT_CHUNK_OVERLAP) -> List[Document]:
    """Split text into ~chunk_size pieces on paragraph/sentence boundaries.

    Used for embedding chunks (small) and for map-reduce summary sections
    (large). Section structure is handled upstream (one Docling chunk per
    section), so no header splitting is needed here.
    """
    if not text or not text.strip():
        return []
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=['\n\n', '\n', '. ', ' ', ''],
    )
    return splitter.split_documents([Document(page_content=text, metadata={})])


def _paper_metadata(document: dict) -> Dict[str, Any]:
    """Paper-level metadata stamped on every record (Chroma accepts no None)."""
    meta = document['_metadata']
    values: Dict[str, Any] = {
        'doc_id': document['_doc_id'],
        'document': document['_doc_id'],
        'paper_title': meta.get('title') or document['_doc_id'],
        'authors': ', '.join(meta.get('authors') or [])[:500],
        'content_hash': document['_content_hash'],
        'article_id': document['_content_hash'],
        'source': str(document.get('source', '')),
        'pdf_path': str(document.get('local_path') or document.get('source') or ''),
        'article_path': str(document.get('_document_path', '')),
    }
    if meta.get('year'):
        values['year'] = int(meta['year'])
    return values


def _records_for_document(
    document: dict,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    log_dir: Path | str | None = None,
) -> tuple[list[dict], list[str]]:
    """Text chunks (references/checklists skipped) plus one record per table."""
    title = document['_metadata'].get('title') or document['_doc_id']
    paper_meta = _paper_metadata(document)
    records: list[dict] = []
    texts: list[str] = []
    skipped_roles = 0

    for chunk in document['_chunks']:
        if chunk['role'] in EXCLUDED_ROLES:
            skipped_roles += 1
            continue
        pieces = split_markdown_text(chunk['text'], chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        for part_index, piece in enumerate(pieces):
            texts.append(f"Paper: {title}\nSection: {chunk['path']}\n\n{piece.page_content}")
            records.append({
                'id': chunk['id'] if len(pieces) == 1 else f"{chunk['id']}::part{part_index}",
                'document': document['_doc_id'],
                'type': 'chunk',
                'pages': chunk['pages'],
                'metadata': {
                    **paper_meta,
                    'section': chunk['path'],
                    'section_title': chunk['title'],
                    'section_role': chunk['role'],
                    'parent_chunk_id': chunk['id'],
                    'chunk_part': part_index,
                    'chunk_parts_total': len(pieces),
                    'has_tables': bool(chunk['tables']),
                    'has_figures': bool(chunk['figures']),
                },
            })

    for table in document['_artifacts']['tables']:
        if table['role'] in EXCLUDED_ROLES or not (table['caption'] or table['markdown']):
            continue
        body = compact_table_markdown(table['markdown'], max_chars=TABLE_EMBED_MAX_CHARS)
        texts.append(f"Paper: {title}\nSection: {table['section']}\nTable: {table['caption']}\n\n{body}")
        records.append({
            'id': table['id'],
            'document': document['_doc_id'],
            'type': 'table',
            'pages': table['pages'],
            'metadata': {
                **paper_meta,
                'section': table['section'],
                'section_title': table['caption'][:200],
                'section_role': table['role'],
                'parent_chunk_id': table['id'],
                'chunk_part': 0,
                'chunk_parts_total': 1,
                'has_tables': True,
                'has_figures': False,
                'table_path': table.get('path') or '',
            },
        })

    log_pipeline_event(
        str(document['_doc_id']), 'chunking_completed',
        f"source_chunks={len(document['_chunks'])} skipped_by_role={skipped_roles} records={len(records)} "
        f"chunk_size={chunk_size} chunk_overlap={chunk_overlap}",
        log_dir,
    )
    return records, texts


# ----------------------------------------------------------------------
# Chroma
# ----------------------------------------------------------------------


def _chroma_metadata(record: dict) -> dict:
    metadata = dict(record.get('metadata', {}))
    metadata.update({
        'source_id': record.get('id', ''),
        'type': record.get('type', ''),
        'pages': json.dumps(record.get('pages', [])),
    })
    return {key: value for key, value in metadata.items() if value is not None}


def _chroma_id(record: dict) -> str:
    return f"{record.get('document', '')}::{record.get('id', '')}"


def document_already_embedded(persist_dir: str, collection_name: str, content_hash: str) -> bool:
    """True if any record with this content_hash is already in the collection."""
    if not content_hash:
        return False
    try:
        collection = get_collection(collection_name, persist_dir, create=False)
        existing = collection.get(where={'content_hash': content_hash}, limit=1)
        return bool(existing and existing.get('ids'))
    except Exception:
        return False


def store_in_chroma(
    records: list[dict],
    embedding_texts: list[str],
    persist_dir: str = DEFAULT_CHROMA_DIR,
    collection_name: str = DEFAULT_COLLECTION,
    batch_size: int = 500,
) -> None:
    """Replace all records of the document(s) in ``records`` (so re-chunking
    never leaves stale ids behind), then upsert in batches."""
    if not records:
        return
    collection = get_collection(collection_name, persist_dir)
    for doc_id in {record['document'] for record in records}:
        collection.delete(where={'document': doc_id})
    for start in range(0, len(records), batch_size):
        batch = records[start:start + batch_size]
        collection.upsert(
            ids=[_chroma_id(record) for record in batch],
            embeddings=[record['embedding'] for record in batch],
            documents=embedding_texts[start:start + batch_size],
            metadatas=[_chroma_metadata(record) for record in batch],
        )
    # Same records into the keyword index. If this fails, the next retriever
    # reconciles the index with Chroma, so embedding never fails over it.
    try:
        get_keyword_index(persist_dir).replace_documents(
            collection_name, [_chroma_id(record) for record in records], embedding_texts,
            [_chroma_metadata(record) for record in records])
    except Exception as exc:
        logger.warning('Keyword index not updated (%s); it is re-synced on the next search.', exc)


def write_embedding_status(document: dict, model: str, records: list[dict], chunk_size: int, chunk_overlap: int,
                           collection_name: str = DEFAULT_COLLECTION) -> Path:
    status = {
        'status': 'completed',
        'collection': collection_name,
        'embedding_model': embedding_signature(),
        'embedded_chunks': len(records),
        'vector_dimension': len(records[0].get('embedding', [])) if records else 0,
        'chunk_size': chunk_size,
        'chunk_overlap': chunk_overlap,
        'content_hash': document.get('_content_hash'),
        'structure': structure_signature(document.get('_chunks', [])),
        'processed_at': datetime.now(timezone.utc).isoformat().replace('+00:00', 'Z'),
    }
    status_path = Path(document['_document_path']).parent / 'embedding_status.json'
    status_path.write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding='utf-8')
    return status_path


# ----------------------------------------------------------------------
# Pipeline
# ----------------------------------------------------------------------


def _run_summary(
    document: dict,
    *,
    model: str,
    ollama_url: Optional[str],
    chroma_dir: str,
    store: bool,
    quiet: bool,
    log_dir,
    summary_model: str,
    summary_base_url: str,
    summary_chunk_size: int,
    summary_chunk_overlap: int,
    summary_kind: str,
    summary_architecture: str,
    summary_collection_name: str,
    summary_num_ctx: int,
    summary_timeout: Optional[float],
    store_summary: bool,
    unload_between_stages: bool,
    embedded_this_run: bool,
    describe_figures: bool,
    export_markdown: bool,
    markdown_path: Optional[str],
    manifest_entry,
) -> None:
    doc_id = document['_doc_id']
    requested = summary_architecture
    summary_architecture = choose_summary_architecture(document, summary_model, summary_architecture)
    if summary_architecture != requested:
        log_pipeline_event(doc_id, 'summary_architecture_switched',
                           f'{requested} -> {summary_architecture}: the paper does not fit the context of {summary_model}',
                           log_dir)
        if not quiet:
            print(style(f"  ↳ {summary_model}: paper larger than its context window, summarizing section by section "
                        "(map_reduce)", Ansi.DIM))
    remote = summary_architecture == 'full_context'
    summary_base_url = _resolve_summary_base_url(summary_architecture, summary_base_url)
    summary_provider = parse_model_ref(summary_model, 'ollama' if not remote else SUMMARY_PROVIDER)[0]
    if unload_between_stages and embedded_this_run and is_local(summary_provider):
        # 4GB GPU: free bge-m3 before the local summarization model loads.
        unload_ollama_model(model, (ollama_url or OLLAMA_EMBED_URL).replace('/api/embed', ''))

    if describe_figures:
        describe_key_figures(document, log_dir=log_dir)

    def _progress(stage: str, current: int, total: int, elapsed: float) -> None:
        if not quiet:
            label = {'map': 'extract', 'collapse': 'consolidate', 'combine': 'synthesize'}.get(stage, stage)
            print(style(f"  ⚙ {label} {current}/{total}  (elapsed {elapsed:.0f}s)", Ansi.DIM), end="\r", flush=True)

    if remote:
        summary_result = summarize_document_full_context(
            document, model=summary_model, base_url=summary_base_url, summary_kind=summary_kind,
            timeout=summary_timeout, summary_architecture=summary_architecture,
            progress_callback=_progress, log_dir=log_dir,
        )
    else:
        summary_result = summarize_document_map_reduce(
            document, model=summary_model, base_url=summary_base_url,
            map_chunk_size=summary_chunk_size, map_chunk_overlap=summary_chunk_overlap,
            summary_kind=summary_kind, num_ctx=summary_num_ctx, timeout=summary_timeout,
            progress_callback=_progress, log_dir=log_dir,
        )
        if unload_between_stages:
            unload_ollama_model(summary_model, summary_base_url)
    if not quiet:
        print()
    if not summary_result:
        return

    summary_result.update({
        'content_hash': document['_content_hash'],
        'source': str(document.get('source', '')),
        'article_path': str(document.get('_document_path', '')),
    })
    save_summary_json(document, summary_result)
    if not quiet:
        note = " [TIMED OUT - partial]" if summary_result.get('timed_out') else ""
        validated = '' if summary_result.get('structured') or summary_kind == 'narrative' else ' [schema validation failed: raw text kept]'
        print(style(
            f"Generated '{summary_kind}' summary in {summary_result.get('elapsed_seconds', 0):.0f}s{note}{validated}",
            Ansi.YELLOW if (note or validated) else Ansi.GREEN,
        ))

    if store and store_summary:
        try:
            store_summary_in_chroma(
                summary_result, persist_dir=chroma_dir, summary_collection_name=summary_collection_name,
                embed_model=model, ollama_embed_url=ollama_url, document=document,
            )
            if not quiet:
                print(style(f"Stored summary in collection '{summary_collection_name}'", Ansi.GREEN, Ansi.BOLD))
        except Exception as exc:
            log_pipeline_event(doc_id, 'summary_storage_failed', f'kind={summary_kind} error={exc}', log_dir, level=logging.WARNING)
            if not quiet:
                print(style(f"Summary generated but could not be stored in Chroma: {exc}", Ansi.YELLOW))
        write_summary_status(document, summary_result, log_dir=log_dir)
        if manifest_entry:
            manifest_entry.mark_summary_completed(kind=summary_kind, collection=summary_collection_name)

    if export_markdown:
        md_path = export_summary_markdown(summary_result, summary_kind, document, markdown_path)
        if md_path is not None:
            log_pipeline_event(doc_id, 'summary_markdown_written', f'markdown_file={md_path}', log_dir)
            if not quiet:
                print(style(f"Wrote Markdown summary to {md_path}", Ansi.GREEN, Ansi.BOLD))


def process_document(
    document_path: str,
    store: bool = False,
    chroma_dir: str = DEFAULT_CHROMA_DIR,
    collection_name: str = DEFAULT_COLLECTION,
    batch_size: int = DEFAULT_BATCH_SIZE,
    model: str = MODEL_NAME,
    ollama_url: Optional[str] = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    log_dir: Path | str | None = None,
    quiet: bool = False,
    summarize: bool = False,
    summary_model: str = SUMMARIZATION_MODEL_NAME,
    summary_base_url: str = OPENROUTER_BASE_URL,
    summary_chunk_size: int = SUMMARY_MAP_CHUNK_SIZE,
    summary_chunk_overlap: int = SUMMARY_MAP_CHUNK_OVERLAP,
    summary_kind: str = DEFAULT_SUMMARY_KIND,
    summary_architecture: str = DEFAULT_SUMMARY_ARCHITECTURE,
    summary_collection_name: str = DEFAULT_SUMMARY_COLLECTION,
    summary_num_ctx: int = SUMMARY_NUM_CTX,
    summary_timeout: Optional[float] = None,
    force_summary: bool = False,
    store_summary: bool = True,
    unload_between_stages: bool = True,
    summarize_only: bool = False,
    force_embed: bool = False,
    export_markdown: bool = False,
    markdown_path: Optional[str] = None,
    manifest_entry: Optional[Any] = None,
    describe_figures: bool = False,
) -> list[dict]:
    """Embed (unless summarize_only) and optionally summarize one document.

    - The duplicate guard skips embedding when a record with the same
      content hash is already in ``collection_name`` (force_embed overrides).
    - summarize_only requires the paper to be embedded already.
    - A summary of an existing kind is skipped unless force_summary.
    """
    document = load_document(document_path)
    doc_id = document['_doc_id']
    content_hash = document['_content_hash']
    if not quiet:
        banner(document_path, model, chunk_size, chunk_overlap)

    records: list[dict] = []
    embedded_this_run = False

    if summarize_only:
        summarize = True
        if not force_embed and not document_already_embedded(chroma_dir, collection_name, content_hash):
            log_pipeline_event(doc_id, 'summarize_only_skipped',
                               f'not embedded in collection={collection_name}; run the embedding stage first',
                               log_dir, level=logging.WARNING)
            if not quiet:
                print(style(f"'{doc_id}' is not embedded in '{collection_name}'. Embed it first; summary skipped.", Ansi.YELLOW))
            return []
    else:
        records, embedding_texts = _records_for_document(document, chunk_size=chunk_size, chunk_overlap=chunk_overlap, log_dir=log_dir)
        if not records:
            log_pipeline_event(doc_id, 'embedding_skipped', 'no chunks found to embed', log_dir, level=logging.WARNING)
            if not summarize:
                return []
        elif (store or summarize) and not force_embed and document_already_embedded(chroma_dir, collection_name, content_hash):
            log_pipeline_event(doc_id, 'embedding_skipped_duplicate',
                               f'content_hash={content_hash[:12]} already in collection={collection_name}', log_dir)
            if not quiet:
                print(style(f"'{doc_id}' already embedded in '{collection_name}' -- skipping embedding.", Ansi.YELLOW))
            if manifest_entry:
                manifest_entry.mark_embed_completed(content_hash=content_hash, chunks_count=len(records), collection=collection_name)
            if summarize and not force_summary:
                records = []
        else:
            if not quiet:
                print(style(f"\n{len(records)} records ready ({len(document['_chunks'])} sections)", Ansi.DIM))

            def _progress(batch_index: int, total_batches: int) -> None:
                if not quiet:
                    print(style(f"  embedding batch {batch_index}/{total_batches}", Ansi.DIM), end="\r", flush=True)

            embeddings = encode_embeddings(embedding_texts, batch_size=batch_size, model=model,
                                           ollama_url=ollama_url, progress_callback=_progress)
            if not quiet:
                print()
            for record, embedding in zip(records, embeddings):
                record['embedding'] = [float(value) for value in embedding]
            embedded_this_run = True

            if store:
                store_in_chroma(records, embedding_texts, persist_dir=chroma_dir, collection_name=collection_name)
                status_path = write_embedding_status(document, model, records, chunk_size, chunk_overlap, collection_name)
                log_pipeline_event(doc_id, 'embedding_indexed',
                                   f'records={len(records)} collection={collection_name} status_file={status_path}', log_dir)
                if not quiet:
                    print(style(f"Stored {len(records)} records in collection '{collection_name}'", Ansi.GREEN, Ansi.BOLD))
                if manifest_entry:
                    manifest_entry.mark_embed_completed(content_hash=content_hash, chunks_count=len(records), collection=collection_name)

    if summarize and not force_summary and summary_already_done(document, summary_kind):
        log_pipeline_event(doc_id, 'summarization_skipped_existing', f'kind={summary_kind} already completed', log_dir)
        if not quiet:
            print(style(f"Summary '{summary_kind}' already exists -- skipping (use --force-summary to redo).", Ansi.YELLOW))
        if manifest_entry:
            manifest_entry.mark_summary_completed(kind=summary_kind, collection=summary_collection_name)
    elif summarize:
        _run_summary(
            document, model=model, ollama_url=ollama_url, chroma_dir=chroma_dir, store=store, quiet=quiet,
            log_dir=log_dir, summary_model=summary_model, summary_base_url=summary_base_url,
            summary_chunk_size=summary_chunk_size, summary_chunk_overlap=summary_chunk_overlap,
            summary_kind=summary_kind, summary_architecture=summary_architecture,
            summary_collection_name=summary_collection_name, summary_num_ctx=summary_num_ctx,
            summary_timeout=summary_timeout, store_summary=store_summary,
            unload_between_stages=unload_between_stages, embedded_this_run=embedded_this_run,
            describe_figures=describe_figures, export_markdown=export_markdown,
            markdown_path=markdown_path, manifest_entry=manifest_entry,
        )

    gc.collect()
    return records


def free_embedding_memory() -> None:
    gc.collect()


# ----------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description='Chunk, embed and index one parsed document into Chroma (optionally summarize it).')
    parser.add_argument('document_path', help='Path to processed/document.json')
    parser.add_argument('--chroma-dir', default=DEFAULT_CHROMA_DIR)
    parser.add_argument('--collection', default=DEFAULT_COLLECTION)
    parser.add_argument('--batch-size', type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument('--model', default=MODEL_NAME)
    parser.add_argument('--ollama-url', default=None)
    parser.add_argument('--chunk-size', type=int, default=DEFAULT_CHUNK_SIZE)
    parser.add_argument('--chunk-overlap', type=int, default=DEFAULT_CHUNK_OVERLAP)
    parser.add_argument('--log-dir', default=None)
    parser.add_argument('--no-store', action='store_true', help='Return records without writing to Chroma.')
    parser.add_argument('--quiet', action='store_true')
    parser.add_argument('--summarize', action='store_true', help='Also generate a summary of the article.')
    parser.add_argument('--summary-architecture', choices=SUMMARY_ARCHITECTURES, default=DEFAULT_SUMMARY_ARCHITECTURE)
    parser.add_argument('--summary-model', default=SUMMARIZATION_MODEL_NAME, type=model_catalog.summary_model_arg,
                        help='LLM for the summary pass: a catalog alias (flash, flash-lite, nemotron, ...) or a provider:model ref.')
    parser.add_argument('--list-models', action=model_catalog.ListModelsAction,
                        help='Show the recommended models for summaries and figure descriptions, then exit.')
    parser.add_argument('--summary-base-url', default=OPENROUTER_BASE_URL)
    parser.add_argument('--summary-chunk-size', type=int, default=SUMMARY_MAP_CHUNK_SIZE)
    parser.add_argument('--summary-chunk-overlap', type=int, default=SUMMARY_MAP_CHUNK_OVERLAP)
    parser.add_argument('--summary-kind', default=DEFAULT_SUMMARY_KIND, choices=available_summary_kinds())
    parser.add_argument('--summary-collection', default=DEFAULT_SUMMARY_COLLECTION)
    parser.add_argument('--no-store-summary', action='store_true')
    parser.add_argument('--summary-num-ctx', type=int, default=SUMMARY_NUM_CTX)
    parser.add_argument('--no-unload-between-stages', action='store_true')
    parser.add_argument('--summary-timeout', type=int, default=SUMMARY_TIMEOUT_SECONDS)
    parser.add_argument('--force-summary', action='store_true')
    parser.add_argument('--summarize-only', action='store_true')
    parser.add_argument('--force-embed', action='store_true')
    parser.add_argument('--describe-figures', action='store_true',
                        help='Describe key figures with SUMMARY_VISION_MODEL before summarizing.')
    parser.add_argument('--export-md', nargs='?', const='', default=None, metavar='PATH')
    parser.add_argument('--facets', action=argparse.BooleanOptionalAction, default=None,
                        help='Extract the corpus inventory facets for this paper (default from INGEST_FACETS, on).')
    args = parser.parse_args()

    records = process_document(
        args.document_path, store=not args.no_store, chroma_dir=args.chroma_dir, collection_name=args.collection,
        batch_size=args.batch_size, model=args.model, ollama_url=args.ollama_url, chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap, log_dir=args.log_dir, quiet=args.quiet, summarize=args.summarize,
        summary_model=args.summary_model, summary_base_url=args.summary_base_url,
        summary_chunk_size=args.summary_chunk_size, summary_chunk_overlap=args.summary_chunk_overlap,
        summary_kind=args.summary_kind, summary_architecture=args.summary_architecture,
        summary_collection_name=args.summary_collection, summary_num_ctx=args.summary_num_ctx,
        summary_timeout=(args.summary_timeout or None), force_summary=args.force_summary,
        store_summary=not args.no_store_summary, unload_between_stages=not args.no_unload_between_stages,
        summarize_only=args.summarize_only, force_embed=args.force_embed,
        export_markdown=args.export_md is not None, markdown_path=(args.export_md or None),
        describe_figures=args.describe_figures,
    )
    from .facets import ensure_facets, ingest_enabled, scan_mentions

    if ingest_enabled() if args.facets is None else args.facets:
        try:
            status, _ = ensure_facets(args.document_path, log_dir=Path(args.log_dir) if args.log_dir else None)
            if status == 'extracted':
                scan_mentions(changed=[Path(args.document_path)])
            if not args.quiet:
                print(style(f'Inventory facets: {status}', Ansi.DIM))
        except DailyQuotaExceeded:
            raise
        except Exception as exc:  # the inventory is optional; never fail the paper over it
            log_pipeline_event(args.document_path, 'facets_failed', str(exc)[:300], args.log_dir, level=logging.WARNING)
    print(json.dumps({'embedded': len(records), 'document_path': args.document_path}, indent=2))


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print(style('\nInterrupted by user (Ctrl+C). Exiting cleanly.', Ansi.YELLOW, Ansi.BOLD))
        sys.exit(130)

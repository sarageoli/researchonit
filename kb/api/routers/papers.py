"""Library, retrieval and the reader: full article, files, PDF and notes."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

from fastapi import APIRouter, File, UploadFile
from fastapi.responses import FileResponse

from kb.api import services
from kb.api.schemas import NoteSave, RetrieveRequest
from kb.api.services import ApiError
from kb import pdfs
from scripts import shared_bib, summarization
from scripts.doc_structure import figure_captions_from_markdown

router = APIRouter(tags=['papers'])


@router.post('/api/retrieve')
def retrieve(body: RetrieveRequest):
    """Retrieval only: the passages a question would be answered from."""
    query = body.query.strip()
    if not query:
        raise ApiError('Query required')
    try:
        retriever = services.retriever_for(body.collection, body.summary_collection)
        sources = retriever.search(query, k=body.k,
                                   filters=services.request_filters(body.filters, body.paper, body.papers, retriever),
                                   hybrid=not body.dense_only)
    except Exception as exc:
        services.logger.error('Retrieval error: %s', exc, exc_info=True)
        raise ApiError(str(exc), 500) from exc
    return {'status': 'success', 'query': query, 'results_count': len(sources),
            'sources': [s.to_dict() for s in sources]}


def _sort_key(sort: str):
    if sort == 'year':
        return lambda p: (p.get('year') or 0, str(p['title']).lower())
    if sort == 'authors':
        return lambda p: (str(p.get('authors') or '').lower(), str(p['title']).lower())
    return lambda p: str(p['title']).lower()


@router.get('/api/papers')
def papers(q: str = '', k: int = 10, collection: Optional[str] = None, summary_collection: Optional[str] = None,
           match: str = '', year_min: Optional[int] = None, year_max: Optional[int] = None,
           summary_kind: str = '', notes: Literal['', 'edited', 'generated', 'none'] = '', inventory: str = '',
           sort: Literal['title', 'year', 'authors'] = 'title', order: Literal['asc', 'desc'] = 'asc',
           offset: int = 0, limit: Optional[int] = None):
    """The library, or ``?q=`` to rank papers for a topic.

    Library filters: ``match`` (in title, authors or id), ``year_min`` /
    ``year_max``, ``summary_kind``, ``notes`` (edited | generated | none),
    ``inventory`` (papers listing a benchmark, attack, defense, metric or
    baseline whose name contains it, e.g. "AgentDojo"); ``sort`` (title |
    year | authors) with ``order``; ``offset`` / ``limit`` page the result.
    ``total`` is the number of papers after filtering; ``notes_counts`` and
    ``summary_kinds`` describe the whole library (for the filter controls)."""
    retriever = services.retriever_for(collection, summary_collection)
    if q.strip():
        return {'status': 'success', 'papers': [h.to_dict() for h in retriever.search_papers(q.strip(), k=k)]}
    listed = retriever.list_papers()
    status = services.notes_status(retriever, listed)
    rows: List[Dict[str, Any]] = [{**p, 'notes': status.get(p['doc_id'])} for p in listed]
    notes_counts = {key: sum((p['notes'] or 'none') == key for p in rows) for key in ('edited', 'generated', 'none')}
    kinds = sorted({k for p in rows for k in p.get('summary_kinds') or [] if k})
    if inventory.strip():
        wanted = _inventory_papers(inventory.strip())
        rows = [p for p in rows if p['doc_id'] in wanted]
    needle = match.strip().casefold()
    if needle:
        rows = [p for p in rows if needle in f"{p['title']} {p.get('authors') or ''} {p['doc_id']}".casefold()]
    if year_min is not None:
        rows = [p for p in rows if (p.get('year') or 0) >= year_min]
    if year_max is not None:
        rows = [p for p in rows if p.get('year') and p['year'] <= year_max]
    if summary_kind:
        rows = [p for p in rows if summary_kind in (p.get('summary_kinds') or [])]
    if notes:
        rows = [p for p in rows if (p['notes'] or 'none') == notes]
    rows.sort(key=_sort_key(sort), reverse=order == 'desc')
    total = len(rows)
    page = rows[max(0, offset):][:limit] if limit is not None else rows[max(0, offset):]
    return {'status': 'success', 'total': total, 'offset': offset, 'papers': page,
            'library_size': len(listed), 'notes_counts': notes_counts, 'summary_kinds': kinds}


def _inventory_papers(text: str) -> set:
    """doc_ids whose inventory has an item whose name (or alias) contains ``text``."""
    from scripts import inventory as corpus_inventory
    from scripts.facets import FACETS

    store, needle, found = corpus_inventory.get_inventory(), text.casefold(), set()
    for facet in FACETS:
        for entry in store.entries(facet):
            if any(needle in name.casefold() for name in [entry['name'], *entry['aliases']]):
                found.update(p['doc_id'] for p in entry['papers'])
    return found


_IMAGE_PLACEHOLDER = re.compile(r'^<!-- image -->\s*$', re.M)
_HEADING = re.compile(r'^(#{1,4})\s+(.+?)\s*$', re.M)


def _slug(text: str) -> str:
    return re.sub(r'[^a-z0-9]+', '-', text.lower()).strip('-')[:80] or 'section'


@router.get('/api/papers/{doc_id}/article')
def paper_article(doc_id: str):
    """The full article as Markdown, figures linked, plus an outline."""
    paper = services.require_paper(doc_id)
    md_path = paper['article_dir'] / 'extracted' / 'article.md'
    if not md_path.is_file():
        raise ApiError('No extracted article text for this paper.', 404)
    markdown = md_path.read_text(encoding='utf-8')
    count = len(_IMAGE_PLACEHOLDER.findall(markdown))
    captions = figure_captions_from_markdown(markdown, count)
    figures = iter(range(1, count + 1))

    def figure(_match):
        index = next(figures)
        caption = (captions[index - 1] or f'Figure {index}').replace(']', ')').replace('[', '(')
        return f'![{caption}](/api/papers/{doc_id}/files/extracted/figures/figure{index}.png)'

    markdown = _IMAGE_PLACEHOLDER.sub(figure, markdown)
    outline = [{'level': len(h), 'title': t, 'id': _slug(t)} for h, t in _HEADING.findall(markdown)]
    return {'status': 'success', 'doc_id': doc_id, 'title': paper['title'], 'year': paper['year'],
            'authors': paper['authors'], 'has_pdf': pdfs.resolve_pdf(doc_id, paper['pdf_path']).exists,
            'markdown': markdown, 'outline': outline}


def _manifest_selector(paper: Dict[str, Any]) -> str:
    """The name ``main.py --article`` matches for this paper: its manifest
    title (normally the PDF file name without extension)."""
    pdf = Path(paper['pdf_path']).name if paper['pdf_path'] else ''
    entry = services.catalog().source_for_doc(Path(paper['article_dir']).name, pdf)
    if entry:
        return entry.get('title') or Path(entry.get('source', '')).stem
    return Path(pdf).stem if pdf else paper['doc_id']


@router.get('/api/papers/{doc_id}/info')
def paper_info(doc_id: str):
    """Where this paper's files live, and the name to pass to ``--article``
    to re-run its pipeline stages (shown in the reader's Files panel)."""
    paper = services.require_paper(doc_id)
    processed = Path(paper['document_path']).parent
    summaries = []
    for path in sorted((processed / 'summaries').glob('*.json')):
        try:
            data = json.loads(path.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            continue
        summaries.append({'kind': path.stem, 'file': str(path), 'model': data.get('model', ''),
                          'generated_at': data.get('generated_at', '')})
    return {'status': 'success', 'doc_id': doc_id, 'selector': _manifest_selector(paper),
            'pdf': pdfs.resolve_pdf(doc_id, paper['pdf_path']).to_dict(),
            'article_dir': str(paper['article_dir']), 'summaries': summaries,
            'summary_versions': summarization.summary_versions(Path(paper['document_path']).parent)}


@router.get('/api/papers/{doc_id}/artifacts')
def paper_artifacts(doc_id: str):
    """Figures and tables by artifact id ("figure-4"), so the summary preview
    can render ``[figure-4]`` references (see shared_bib.embed_artifact_refs)."""
    paper = services.require_paper(doc_id)
    from scripts.embedding_stage import load_document

    return {'status': 'success', 'artifacts': shared_bib.artifact_index(load_document(paper['document_path']))}


@router.get('/api/papers/{doc_id}/files/{relative:path}')
def paper_file(doc_id: str, relative: str):
    paper = services.require_paper(doc_id)
    try:
        target = shared_bib.safe_join(paper['article_dir'], relative)
    except ValueError as exc:
        raise ApiError(str(exc)) from exc
    if not target.is_file():
        raise ApiError('File not found', 404)
    return FileResponse(target)


@router.get('/api/papers/{doc_id}/pdf')
def paper_pdf(doc_id: str):
    """The original in the shared bibliography when it has one, else the
    library copy; 404 says why when neither can be found."""
    paper = services.paper_record(doc_id)
    if paper is None:
        raise ApiError(f'Unknown paper {doc_id}', 404)
    location = pdfs.resolve_pdf(doc_id, paper['pdf_path'])
    if not location.exists:
        raise ApiError(f'PDF not available: {location.reason}', 404)
    # inline: the browser shows it instead of downloading
    return FileResponse(location.path, media_type='application/pdf', content_disposition_type='inline',
                        filename=location.path.name, headers={'X-PDF-Origin': location.origin})


@router.get('/api/papers/{doc_id}/summaries/{kind}/versions/{version}')
def summary_version(doc_id: str, kind: str, version: str):
    """An earlier generated summary (kept when it was regenerated) as Markdown."""
    paper = services.require_paper(doc_id)
    content = shared_bib.generated_markdown(paper['document_path'], kind, version)
    if not content:
        raise ApiError(f'No earlier {kind} summary {version!r} for {doc_id}', 404)
    return {'status': 'success', 'kind': kind, 'version': version, 'content': content}


@router.get('/api/papers/{doc_id}/notes')
def read_notes(doc_id: str, kind: str = 'narrative'):
    """The note: the shared-bib file if there is one, else the generated summary."""
    paper = services.require_paper(doc_id)
    try:
        return {'status': 'success', **shared_bib.read_note(paper, kind, shared_bib.shared_root())}
    except ValueError as exc:
        raise ApiError(str(exc)) from exc


@router.put('/api/papers/{doc_id}/notes')
def save_notes(doc_id: str, body: NoteSave):
    """Save the note to the shared bib; 409 with the current text if the file
    changed since ``base_mtime``."""
    paper = services.require_paper(doc_id)
    try:
        saved = shared_bib.write_note(paper, body.kind, body.content, body.base_mtime, shared_bib.shared_root(),
                                      force=body.force)
    except shared_bib.Conflict as conflict:
        raise ApiError(str(conflict), 409, mtime=conflict.mtime, content=conflict.content) from conflict
    except PermissionError as exc:
        raise ApiError(str(exc), 403) from exc
    except ValueError as exc:
        raise ApiError(str(exc)) from exc
    services.logger.info('Saved note %s (%s) to %s', doc_id, body.kind, saved['path'])
    services.notes_cache['at'] = 0.0
    return {'status': 'success', **saved}


@router.post('/api/papers/{doc_id}/notes/images')
def save_note_image(doc_id: str, image: Optional[UploadFile] = File(None)):
    paper = services.require_paper(doc_id)
    if image is None:
        raise ApiError('No image uploaded')
    extension = (image.content_type or '').split('/')[-1].replace('jpeg', 'jpg') or Path(image.filename or '').suffix
    try:
        relative = shared_bib.save_image(paper, image.file.read(), extension, shared_bib.shared_root())
    except PermissionError as exc:
        raise ApiError(str(exc), 403) from exc
    except ValueError as exc:
        raise ApiError(str(exc)) from exc
    return {'status': 'success', 'path': relative}


@router.get('/api/papers/{doc_id}/shared/{relative:path}')
def paper_shared_file(doc_id: str, relative: str):
    paper = services.require_paper(doc_id)
    try:
        target = shared_bib.shared_file(paper, relative, shared_bib.shared_root())
    except ValueError as exc:
        raise ApiError(str(exc)) from exc
    if target is None:
        raise ApiError('File not found', 404)
    return FileResponse(target)


# Last: "{paper:path}" would otherwise shadow ".../files/<x>/summary".
@router.get('/api/papers/{paper:path}/summary')
def paper_summary(paper: str, kind: Optional[str] = None, collection: Optional[str] = None,
                  summary_collection: Optional[str] = None):
    summary = services.retriever_for(collection, summary_collection).get_summary(paper, kind)
    if not summary:
        raise ApiError(f'No stored summary for {paper}', 404)
    return {'status': 'success', 'summary': summary}

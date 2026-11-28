"""Pipeline stages as the scheduler runs them, in-process.

Each stage is one step for one paper and reuses the pipeline functions the
CLI uses (``pdf_parser.parse_document``, ``embedding_stage.process_document``,
``facets.ensure_facets``), so results, manifest records and files are the
same as with ``main.py``. ``pools(job)`` names the resource pools a stage
needs (see kb/resources.py).

Docling converters are cached and reused across papers (one per parse slot),
instead of being rebuilt for every paper; ``release_converters`` frees them
when the queue is idle.
"""

from __future__ import annotations

import gc
import glob
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Dict, Iterator, List, Optional, Tuple

from kb.config import ROOT_DIR

if TYPE_CHECKING:
    from kb.scheduler import Job

OUTPUT_DIR = ROOT_DIR / 'output'
FOLDER_OUTPUT = OUTPUT_DIR / 'folder'


class StageError(RuntimeError):
    """A stage failed for a reason worth showing as is."""


@dataclass(frozen=True)
class Stage:
    name: str
    run: Callable[['Job', 'StageContext'], None]
    pools: Callable[['Job'], List[str]]
    heavy: bool = False


@dataclass
class StageContext:
    log: Callable[[str], None]


# ----------------------------------------------------------------------
# Docling converters, reused across papers
# ----------------------------------------------------------------------

_converters: Dict[Tuple[bool, bool], List[object]] = {}
_converters_lock = threading.Lock()


@contextmanager
def docling_converter(ocr: bool, figures: bool) -> Iterator[object]:
    key = (ocr, figures)
    with _converters_lock:
        free = _converters.setdefault(key, [])
        converter = free.pop() if free else None
    if converter is None:
        from scripts.pdf_parser import make_docling_converter

        converter = make_docling_converter(do_ocr=ocr, figures=figures)
    try:
        yield converter
    finally:
        with _converters_lock:
            _converters.setdefault(key, []).append(converter)


def release_converters() -> None:
    with _converters_lock:
        _converters.clear()
    gc.collect()


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------


def _manifest_entry(job: 'Job'):
    """(manager, entry) for the job's PDF, adding the entry when new."""
    from scripts.manifest_manager import ManifestManager

    manager = ManifestManager()
    entry = manager.get_entry(job.pdf_path) if job.pdf_path else None
    if entry is None and job.doc_id:
        source = (manager.catalog.source_for_doc(job.doc_id) or {}).get('source')
        entry = manager.get_entry(source) if source else None
    if entry is None:
        if not job.pdf_path:
            raise StageError(f'No PDF known for {job.doc_id or job.source}.')
        entry = manager.add_entry(job.pdf_path, 'file', Path(job.pdf_path).stem)
        manager.save()
    return manager, entry


def document_path(job: 'Job', entry=None) -> str:
    """processed/document.json of the job's paper."""
    if job.json_path and Path(job.json_path).is_file():
        return job.json_path
    candidates = [entry.get_parse_output_path()] if entry is not None else []
    if job.doc_id:
        candidates += [str(FOLDER_OUTPUT / job.doc_id / 'processed' / 'document.json'),
                       *glob.glob(str(OUTPUT_DIR / '*' / job.doc_id / 'processed' / 'document.json'))]
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            job.json_path = candidate
            return candidate
    raise StageError(f'{job.doc_id or job.name} has not been parsed yet.')


def _provider(model_ref: str) -> str:
    from scripts.providers import parse_model_ref
    from scripts.summarization import SUMMARY_PROVIDER

    return parse_model_ref(model_ref, SUMMARY_PROVIDER)[0]


def summary_model(job: 'Job') -> str:
    from scripts.summarization import SUMMARIZATION_MODEL_NAME

    return job.options.summary_model or SUMMARIZATION_MODEL_NAME


def facets_model(job: 'Job') -> str:
    from scripts.facets import default_model

    return job.options.facets_model or default_model()


def llm_pools(model_ref: str) -> List[str]:
    from scripts.providers import is_local

    provider = _provider(model_ref)
    return [f'llm:{provider}'] + (['gpu'] if is_local(provider) else [])


def _embed_pools(_job: 'Job') -> List[str]:
    from scripts.vectorstore import EMBED_PROVIDER

    return ['write'] + (['gpu'] if EMBED_PROVIDER in ('ollama', 'local') else [])


# ----------------------------------------------------------------------
# Stages
# ----------------------------------------------------------------------


def run_download(job: 'Job', ctx: StageContext) -> None:
    from scripts.ingest_jobs import fetch_pdf, store_pdf, suggest_name, DEFAULT_SOURCE_DIR

    ctx.log(f'Downloading {job.source}')
    fetched = fetch_pdf(job.source)
    path, duplicate = store_pdf(fetched.data, suggest_name(fetched.url, fetched.title, job.name_hint),
                                Path(job.source_dir) if job.source_dir else DEFAULT_SOURCE_DIR)
    job.set_pdf(path, duplicate)
    ctx.log(f'{"Already in the library as" if duplicate else "Saved as"} {path.name}')


def _restore_if_trashed(job: 'Job', ctx: StageContext) -> None:
    """The same PDF is in the trash: bring that paper back instead of
    processing it again (its records were kept)."""
    from kb.library import find_trashed_pdf, restore

    if job.origin == 'paper' or not job.pdf_path:
        return
    doc_id = find_trashed_pdf(Path(job.pdf_path))
    if not doc_id:
        return
    new_copy = Path(job.pdf_path)
    restored = restore(doc_id)
    original = Path(restored.get('pdf_path') or '')
    if original.is_file() and original.resolve() != new_copy.resolve():
        new_copy.unlink(missing_ok=True)  # keep one copy: the original file name
        job.set_pdf(original, duplicate=True)
    job.doc_id = doc_id
    ctx.log(f'This PDF was in the trash as {doc_id}: restored it instead of processing it again')


def run_parse(job: 'Job', ctx: StageContext) -> None:
    from scripts.pdf_parser import parse_document

    _restore_if_trashed(job, ctx)
    manager, entry = _manifest_entry(job)
    force = job.origin == 'paper' and 'parse' in job.options.actions
    if entry.is_parse_completed() and not force:
        job.json_path = entry.get_parse_output_path() or ''
        ctx.log('Already parsed: reusing the Docling output')
        return
    ctx.log('Parsing with Docling')
    with docling_converter(job.options.ocr, job.options.figures) as converter:
        result = parse_document(entry.source, FOLDER_OUTPUT, entry.source_type, entry.title, converter=converter,
                                manifest_entry=entry, figures_enabled=job.options.figures, force=force)
    manager.save()
    if result.get('status') == 'error':
        raise StageError(f"Parsing failed: {result.get('error', 'unknown error')}")
    job.json_path = result['json_path']
    job.doc_id = Path(result['article_dir']).name
    ctx.log(f"Parsed ({result.get('status')})")


def run_embed(job: 'Job', ctx: StageContext) -> None:
    from scripts.embedding_stage import process_document

    manager, entry = _manifest_entry(job)
    force = job.origin == 'paper' and bool({'parse', 'embed'} & set(job.options.actions))
    records = process_document(document_path(job, entry), store=True, quiet=True, manifest_entry=entry,
                               force_embed=force, unload_between_stages=False)
    manager.save()
    ctx.log(f'Embedded {len(records)} records' if records else 'Already embedded: kept')


def run_summarize(job: 'Job', ctx: StageContext) -> None:
    from scripts.embedding_stage import process_document

    manager, entry = _manifest_entry(job)
    path = document_path(job, entry)
    for kind in job.options.summary_kinds:
        if kind in job.progress.setdefault('summarized', []):
            continue  # done before a pause or restart
        ctx.log(f'Summary {kind} with {summary_model(job)}')
        process_document(path, store=True, quiet=True, summarize=True, summarize_only=True, summary_kind=kind,
                         summary_model=summary_model(job),
                         summary_architecture=job.options.summary_architecture or _default_architecture(),
                         force_summary=job.options.force_summary, describe_figures=job.options.describe_figures,
                         manifest_entry=entry, unload_between_stages=False)
        manager.save()
        if not entry.is_summary_completed(kind):
            raise StageError(f'Summary {kind} was not produced; see the log for the reason.')
        job.progress['summarized'].append(kind)
        ctx.log(f'Summary {kind} done')
    _export_to_repository(job, entry, path, ctx)


def _export_to_repository(job: 'Job', entry, path, ctx: StageContext) -> None:
    """Copy the new summaries into the paper repository (PAPERS_DIR) when
    PAPERS_EXPORT_SUMMARIES is on. Never fails the job."""
    from scripts import shared_bib

    root = shared_bib.shared_root()
    if root is None or not shared_bib.export_enabled() or not job.options.summary_kinds:
        return
    try:
        source = (getattr(entry, 'data', None) or {}).get('source', '')
        paper = {'doc_id': job.doc_id or Path(path).parent.parent.name, 'document_path': str(path),
                 'pdf_path': job.pdf_path or source}
        outcome = shared_bib.export_summaries(paper, list(job.options.summary_kinds), root)
        ctx.log('Paper repository: ' + ', '.join(f'{k} {v}' for k, v in outcome.items()))
    except Exception as exc:
        ctx.log(f'Paper repository: not updated ({exc})')


def _default_architecture() -> str:
    from scripts.summarization import DEFAULT_SUMMARY_ARCHITECTURE

    return DEFAULT_SUMMARY_ARCHITECTURE


def run_facets(job: 'Job', ctx: StageContext) -> None:
    from scripts.facets import ensure_facets

    model = facets_model(job)
    ctx.log(f'Inventory with {model}')
    force = job.origin == 'paper' and 'facets' in job.options.actions
    status, record = ensure_facets(document_path(job), model=model, force=force)
    if status == 'extracted':
        job.progress['facets_changed'] = True
        items = sum(s['items'] for s in (record or {}).get('stats', {}).values())
        ctx.log(f'Inventory: {items} items extracted')
    else:
        ctx.log('Inventory already current: kept')


STAGES: Dict[str, Stage] = {
    'download': Stage('download', run_download, lambda job: ['download']),
    'parse': Stage('parse', run_parse, lambda job: ['parse'], heavy=True),
    'embed': Stage('embed', run_embed, _embed_pools),
    'summarize': Stage('summarize', run_summarize, lambda job: llm_pools(summary_model(job))),
    'facets': Stage('facets', run_facets, lambda job: llm_pools(facets_model(job))),
}


def quota_pool(stage: str, job: 'Job') -> Optional[str]:
    """The pool to pause when a stage hits a daily quota."""
    if stage == 'summarize':
        return f'llm:{_provider(summary_model(job))}'
    if stage == 'facets':
        return f'llm:{_provider(facets_model(job))}'
    return None


def finish_batch(changed_facets: List[str], log: Callable[[str], None]) -> None:
    """Once per batch: the inventory mention scan for the papers whose facets
    changed, fresh retrievers, and Docling converters released."""
    if changed_facets:
        from scripts.facets import scan_mentions

        added = scan_mentions(changed=[Path(p) for p in changed_facets])
        log(f'Inventory mention scan over {len(changed_facets)} paper(s): added {added}')
    from scripts.retrieval import reset_retrievers

    reset_retrievers()
    release_converters()

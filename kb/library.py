"""Removing papers from the library: trash (reversible), restore, purge.

Two steps so a mistake costs nothing:

- **trash**: instant and reversible. The paper is marked ``trashed`` in the
  catalog, which hides it from search, listings and the inventory; its PDF
  (when it lives in bib/articles) and its output folder move to
  ``DATA_DIR/trash/<doc_id>-<time>/``. Nothing is re-embedded on restore.
- **restore**: moves the files back and marks the paper active again.
- **purge**: permanent. Deletes the paper's records from every Chroma
  collection and from the keyword index, its catalog rows, its
  paper_metadata.json entry and the trash folder.

``removal_plan`` lists everything a paper owns (the dry run shown before
deleting). Notes in the shared notes folder (SHARED_BIB_DIR) are never
deleted: they are yours; the plan shows where they are.

The inventory follows: a trashed paper's facets leave with its folder, and
the "mentioned" items it caused in other papers (names only it contributed)
are dropped; a restore scans them back.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from kb.catalog import Catalog, get_catalog
from kb.paths import here
from kb.config import ROOT_DIR, get_settings, library_dir

TRASH_FILE = 'trash.json'
OUTPUT_DIR = ROOT_DIR / 'output'
LIBRARY_PDF_DIR = library_dir()


class LibraryError(RuntimeError):
    pass


def trash_dir() -> Path:
    return get_settings().data_dir / 'trash'


def _size(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    return sum(p.stat().st_size for p in path.rglob('*') if p.is_file()) if path.is_dir() else 0


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def _inside(path: Path, folder: Path) -> bool:
    try:
        path.resolve().relative_to(folder.resolve())
        return True
    except ValueError:
        return False


# ----------------------------------------------------------------------
# What a paper owns
# ----------------------------------------------------------------------


@dataclass
class RemovalPlan:
    doc_id: str
    title: str = ''
    status: str = 'active'
    article_dir: str = ''
    article_bytes: int = 0
    pdf_path: str = ''
    pdf_bytes: int = 0
    pdf_moved: bool = False             # only PDFs inside bib/articles are moved / deleted
    records: Dict[str, int] = field(default_factory=dict)   # Chroma collection -> records
    keyword_records: int = 0
    manifest_sources: List[str] = field(default_factory=list)
    metadata_override: bool = False
    active_jobs: List[str] = field(default_factory=list)
    conversations: int = 0              # chats citing it (they keep their text)
    notes: List[str] = field(default_factory=list)          # shared notes: kept
    mention_names: List[str] = field(default_factory=list)  # inventory names only this paper contributed
    trash_path: str = ''

    def to_dict(self) -> dict:
        return asdict(self)


def _where(doc_id: str) -> dict:
    return {'$or': [{'doc_id': doc_id}, {'document': doc_id}]}


def _paper_meta(doc_id: str) -> Dict[str, Any]:
    from scripts.keyword_index import get_index
    from scripts.vectorstore import DEFAULT_COLLECTION

    return get_index().paper_meta(DEFAULT_COLLECTION, doc_id)


def _article_dir(doc_id: str, meta: Dict[str, Any]) -> Optional[Path]:
    """The paper's output folder, only ever inside this checkout's output/."""
    article = here(meta.get('article_path') or '')
    if article and Path(article).is_file() and _inside(Path(article), OUTPUT_DIR):
        return Path(article).parent.parent
    for candidate in OUTPUT_DIR.glob(f'*/{doc_id}'):
        if (candidate / 'processed').is_dir():
            return candidate
    return None


def _records(doc_id: str) -> Dict[str, int]:
    from scripts.vectorstore import get_client

    counts = {}
    for collection in get_client().list_collections():
        found = len(collection.get(where=_where(doc_id), include=[])['ids'])
        if found:
            counts[collection.name] = found
    return counts


def _catalog_pdf(catalog: Catalog, article: Optional[Path]) -> str:
    """The PDF of the catalog entry parsed into ``article`` (for a paper with
    no vector records, e.g. one whose embedding never finished)."""
    if article is None:
        return ''
    for entry in catalog.load_sources():
        output = ((entry.get('stages') or {}).get('parse') or {}).get('output_path') or ''
        if output and Path(here(output)).parent.parent == article:
            return entry.get('source', '')
    return ''


def _sources(catalog: Catalog, doc_id: str, pdf_path: str) -> List[str]:
    sources = []
    for entry in catalog.load_sources():
        output = ((entry.get('stages') or {}).get('parse') or {}).get('output_path') or ''
        if (output and Path(output).parent.parent.name == doc_id) or \
                (pdf_path and Path(entry.get('source', '')).name.casefold() == Path(pdf_path).name.casefold()):
            sources.append(entry['source'])
    return sources


def _exclusive_names(doc_id: str) -> List[str]:
    """Inventory names extracted only from this paper (other papers' passing
    mentions of them exist only because this paper taught the scan the name)."""
    from scripts.facets import SCANNED_FACETS, document_paths, load_facets

    own, others = set(), set()
    for path in document_paths():
        record = load_facets(path) or {}
        names = {item['name'] for facet in SCANNED_FACETS
                 for item in (record.get('facets') or {}).get(facet, []) if item.get('verified')}
        (own if record.get('doc_id') == doc_id or path.parent.parent.name == doc_id else others).update(names)
    return sorted(own - others)


def _conversations_citing(doc_id: str) -> int:
    folder = ROOT_DIR / 'logs' / 'conversations'
    needle = f'"doc_id": "{doc_id}"'
    return sum(1 for path in folder.glob('*.json') if needle in path.read_text(encoding='utf-8', errors='ignore')) \
        if folder.is_dir() else 0


def _notes(doc_id: str, pdf_path: str) -> List[str]:
    try:
        from scripts import shared_bib

        root = shared_bib.shared_root()
        folder = shared_bib.find_folder(root, doc_id, pdf_path) if root is not None else None
        return sorted(str(p) for p in folder.glob('*.md')) if folder and folder.is_dir() else []
    except Exception:
        return []


def removal_plan(doc_id: str, scheduler=None, catalog: Optional[Catalog] = None) -> RemovalPlan:
    """Everything that belongs to a paper (nothing is changed)."""
    from scripts import doc_structure

    catalog = catalog or get_catalog()
    status = catalog.paper_status(doc_id)
    plan = RemovalPlan(doc_id=doc_id, status=status)
    if status == 'trashed':
        record = _trash_record(doc_id)
        plan.trash_path = record.get('trash_path', '')
        plan.title = record.get('title', doc_id)
        plan.pdf_path, plan.article_dir = record.get('pdf_path', ''), record.get('article_dir', '')
        plan.pdf_moved = bool(record.get('pdf_moved'))
        plan.article_bytes = _size(Path(plan.trash_path)) if plan.trash_path else 0
    else:
        meta = _paper_meta(doc_id)
        article = _article_dir(doc_id, meta)
        if not meta and article is None:
            raise LibraryError(f'Unknown paper {doc_id!r}')
        plan.title = meta.get('paper_title') or doc_id
        plan.article_dir = str(article or '')
        plan.article_bytes = _size(article) if article else 0
        pdf_path = meta.get('pdf_path') or _catalog_pdf(catalog, article)
        pdf = Path(here(pdf_path or ''))
        if pdf_path and pdf.is_file():
            plan.pdf_path, plan.pdf_bytes = str(pdf), pdf.stat().st_size
            plan.pdf_moved = _inside(pdf, LIBRARY_PDF_DIR)
        plan.mention_names = _exclusive_names(doc_id)
    plan.records = _records(doc_id)
    from scripts.keyword_index import get_index
    from scripts.vectorstore import DEFAULT_COLLECTION

    index = get_index()
    plan.keyword_records = sum(len(index.records(name, [doc_id])) for name in set(plan.records) | {DEFAULT_COLLECTION})
    plan.manifest_sources = _sources(catalog, doc_id, plan.pdf_path)
    plan.metadata_override = doc_id in doc_structure.load_metadata_overrides(doc_structure.METADATA_OVERRIDES_PATH)
    if scheduler is not None:
        plan.active_jobs = [j['id'] for j in scheduler.list() if j['doc_id'] == doc_id and
                            j['status'] in ('queued', 'waiting', 'running')]
    plan.conversations = _conversations_citing(doc_id)
    plan.notes = _notes(doc_id, plan.pdf_path)
    return plan


# ----------------------------------------------------------------------
# Trash / restore / purge
# ----------------------------------------------------------------------


def _trash_record(doc_id: str) -> Dict[str, Any]:
    for folder in sorted(trash_dir().glob(f'{doc_id}-*'), reverse=True):
        path = folder / TRASH_FILE
        if path.is_file():
            record = json.loads(path.read_text(encoding='utf-8'))
            if record.get('doc_id') == doc_id:
                return {**record, 'trash_path': str(folder)}
    return {}


def _after_change(changed: Optional[List[Path]] = None, pruned: bool = False) -> None:
    """Fresh retrievers; inventory mentions rescanned for a restored paper."""
    from scripts.retrieval import reset_retrievers

    reset_retrievers()
    if changed:
        from scripts.facets import scan_mentions

        scan_mentions(changed=changed)


def prune_mentions(names: List[str]) -> int:
    """Drop "mentioned" items for ``names`` from every paper's facets."""
    from scripts.facets import document_paths, load_facets, save_facets

    if not names:
        return 0
    dropped = 0
    wanted = set(names)
    for path in document_paths():
        record = load_facets(path)
        if not record or not record.get('mentions'):
            continue
        before = sum(len(v) for v in record['mentions'].values())
        record['mentions'] = {facet: [m for m in items if m.get('name') not in wanted]
                              for facet, items in record['mentions'].items()}
        removed = before - sum(len(v) for v in record['mentions'].values())
        if removed:
            dropped += removed
            save_facets(path, record)
    return dropped


def trash(doc_id: str, keep_pdf: bool = False, scheduler=None, catalog: Optional[Catalog] = None) -> RemovalPlan:
    """Hide the paper now and move its files to the trash (reversible)."""
    catalog = catalog or get_catalog()
    if catalog.paper_status(doc_id) == 'trashed':
        raise LibraryError(f'{doc_id} is already in the trash.')
    plan = removal_plan(doc_id, scheduler, catalog)
    if any((scheduler.get(job_id) or {}).get('status') == 'running' for job_id in plan.active_jobs):
        raise LibraryError(f'A job is processing {doc_id} right now; cancel it or wait until it finishes.')
    for job_id in plan.active_jobs:  # queued or waiting
        scheduler.cancel(job_id)
    catalog.set_status(doc_id, 'trashed')  # hidden from search and listings from here on
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')
    folder = trash_dir() / f'{doc_id}-{stamp}'
    folder.mkdir(parents=True, exist_ok=True)
    record = {'doc_id': doc_id, 'title': plan.title, 'trashed_at': stamp, 'article_dir': plan.article_dir,
              'pdf_path': plan.pdf_path, 'pdf_moved': False, 'pdf_sha256': '', 'mention_names': plan.mention_names}
    if plan.pdf_path and Path(plan.pdf_path).is_file():
        record['pdf_sha256'] = _sha256(Path(plan.pdf_path))
    try:
        if plan.article_dir and Path(plan.article_dir).is_dir():
            shutil.move(plan.article_dir, str(folder / 'article'))
        if plan.pdf_moved and not keep_pdf:
            shutil.move(plan.pdf_path, str(folder / Path(plan.pdf_path).name))
            record['pdf_moved'] = True
    finally:
        (folder / TRASH_FILE).write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding='utf-8')
    prune_mentions(plan.mention_names)
    catalog.log_event('trashed', doc_id, trash=str(folder), records=plan.records)
    _after_change()
    plan.status, plan.trash_path, plan.pdf_moved = 'trashed', str(folder), record['pdf_moved']
    return plan


def restore(doc_id: str, catalog: Optional[Catalog] = None) -> Dict[str, Any]:
    """Move a trashed paper's files back and make it visible again."""
    catalog = catalog or get_catalog()
    if catalog.paper_status(doc_id) != 'trashed':
        raise LibraryError(f'{doc_id} is not in the trash.')
    record = _trash_record(doc_id)
    if not record:
        raise LibraryError(f'No trash folder found for {doc_id}.')
    folder = Path(record['trash_path'])
    article = folder / 'article'
    if record.get('article_dir') and article.is_dir():
        if Path(record['article_dir']).exists():
            raise LibraryError(f"{record['article_dir']} exists again; move it away before restoring.")
        Path(record['article_dir']).parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(article), record['article_dir'])
    if record.get('pdf_moved'):
        source, target = folder / Path(record['pdf_path']).name, Path(record['pdf_path'])
        if target.exists():
            if _sha256(target) != record.get('pdf_sha256'):
                raise LibraryError(f'{target} exists with different content; rename it before restoring.')
            source.unlink(missing_ok=True)  # the same PDF was added again meanwhile
        elif source.is_file():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(source), str(target))
    shutil.rmtree(folder, ignore_errors=True)
    catalog.set_status(doc_id, 'active')
    catalog.log_event('restored', doc_id)
    facets_json = Path(record.get('article_dir') or '') / 'processed' / 'document.json'
    _after_change(changed=[facets_json] if facets_json.is_file() else None)
    return {'doc_id': doc_id, 'article_dir': record.get('article_dir'), 'pdf_path': record.get('pdf_path')}


def purge(doc_id: str, catalog: Optional[Catalog] = None) -> RemovalPlan:
    """Permanently delete a trashed paper: records, index, catalog rows, files."""
    from scripts import doc_structure
    from scripts.fileio import atomic_write_text
    from scripts.keyword_index import get_index
    from scripts.vectorstore import get_client

    catalog = catalog or get_catalog()
    if catalog.paper_status(doc_id) != 'trashed':
        raise LibraryError(f'{doc_id} must be in the trash before it can be deleted permanently.')
    plan = removal_plan(doc_id, catalog=catalog)
    for collection in get_client().list_collections():
        collection.delete(where=_where(doc_id))
        get_index().remove_documents(collection.name, [doc_id])
    catalog.delete_sources(plan.manifest_sources)
    catalog.delete_paper(doc_id)
    overrides = doc_structure.load_metadata_overrides(doc_structure.METADATA_OVERRIDES_PATH)
    if overrides.pop(doc_id, None) is not None:
        atomic_write_text(doc_structure.METADATA_OVERRIDES_PATH, json.dumps(overrides, ensure_ascii=False, indent=2))
    if plan.trash_path:
        shutil.rmtree(plan.trash_path, ignore_errors=True)
    catalog.log_event('purged', doc_id, records=plan.records)
    _after_change()
    return plan


def list_trash(catalog: Optional[Catalog] = None) -> List[Dict[str, Any]]:
    catalog = catalog or get_catalog()
    items = []
    for doc_id in sorted(catalog.trashed_ids()):
        record = _trash_record(doc_id)
        items.append({'doc_id': doc_id, 'title': record.get('title', doc_id),
                      'trashed_at': catalog.paper_trashed_at(doc_id), 'trash_path': record.get('trash_path', ''),
                      'bytes': _size(Path(record['trash_path'])) if record.get('trash_path') else 0,
                      'pdf_moved': bool(record.get('pdf_moved'))})
    return items


def purge_older_than(days: float, catalog: Optional[Catalog] = None) -> List[str]:
    """Permanently delete papers trashed more than ``days`` ago."""
    catalog = catalog or get_catalog()
    cutoff = time.time() - days * 86400
    purged = []
    for item in list_trash(catalog):
        trashed = item['trashed_at']
        when = datetime.fromisoformat(trashed.replace('Z', '+00:00')).timestamp() if trashed else 0
        if when < cutoff:
            purge(item['doc_id'], catalog)
            purged.append(item['doc_id'])
    return purged


def find_trashed_pdf(pdf: Path) -> Optional[str]:
    """doc_id of a trashed paper with the same PDF content, if any."""
    if not trash_dir().is_dir() or not pdf.is_file():
        return None
    digest = _sha256(pdf)
    for path in trash_dir().glob(f'*/{TRASH_FILE}'):
        record = json.loads(path.read_text(encoding='utf-8'))
        if record.get('pdf_sha256') == digest:
            return record['doc_id']
    return None

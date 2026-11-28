"""Where a paper's PDF is, and whether the PDF library is in step with the catalog.

There can be up to three copies of a paper's PDF:

* the **shared bibliography** (``SHARED_BIB_DIR``, one folder per paper,
  usually a synced cloud folder): the original, readable by everyone the
  folder is shared with;
* the **library folder** (``LIBRARY_DIR``, default ``bib/articles``), where
  papers added by URL or upload are stored;
* the path recorded when the paper was parsed (``pdf_path`` in its records),
  which may point at another checkout or a folder that has since moved.

:func:`resolve_pdf` picks one in that order, so the reader always opens the
original when the shared bibliography has it, and reports *why* when no copy
can be found. :func:`scan_library` compares the PDFs on disk with the catalog
by content hash (the same file under another name is not a new paper) and
classifies each one as new, modified, processed, pending, trashed or a
duplicate; :func:`missing_sources` lists catalog papers whose PDF is gone.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from kb.config import library_dir
from kb.paths import here

# Status of a PDF found on disk, compared with the catalog.
NEW = 'new'                # not in the catalog: parse it
MODIFIED = 'modified'      # same paper name, different content than what was parsed
PENDING = 'pending'        # in the catalog, but parsing or embedding did not finish
PROCESSED = 'processed'    # parsed and embedded (summaries listed separately)
TRASHED = 'trashed'        # in the trash: adding it restores it
DUPLICATE = 'duplicate'    # same bytes as another PDF in the scan
UNAVAILABLE = 'unavailable'  # cannot be read (e.g. a cloud-only file not downloaded yet)
STATUSES = (NEW, MODIFIED, PENDING, PROCESSED, TRASHED, DUPLICATE, UNAVAILABLE)


@dataclass
class PdfLocation:
    path: Optional[Path]
    origin: str                 # 'shared' | 'library' | 'recorded' | 'missing'
    recorded: str = ''          # the path stored with the paper
    reason: str = ''            # why it is missing

    @property
    def exists(self) -> bool:
        return self.path is not None

    def to_dict(self) -> Dict[str, Any]:
        return {'name': self.path.name if self.path else Path(self.recorded).name,
                'path': str(self.path) if self.path else self.recorded,
                'origin': self.origin, 'exists': self.exists, 'reason': self.reason}


def _shared_root(root: Optional[Path]) -> Optional[Path]:
    from scripts import shared_bib

    return root if root is not None else shared_bib.shared_root()


def _shared_pdf(root: Path, doc_id: str, recorded: str) -> Optional[Path]:
    from scripts import shared_bib

    folder = shared_bib.find_folder(root, doc_id, recorded)
    if folder is None:
        return None
    pdfs = sorted(folder.glob('*.pdf'))
    wanted = {doc_id.casefold(), Path(recorded).stem.casefold()}
    return next((p for p in pdfs if p.stem.casefold() in wanted), pdfs[0] if pdfs else None)


def resolve_pdf(doc_id: str, recorded: str = '', shared_root: Optional[Path] = None) -> PdfLocation:
    """The PDF to open for a paper: shared bibliography, then the recorded
    path (mapped into this checkout), then the library folder by file name."""
    root = _shared_root(shared_root)
    if root is not None:
        try:
            shared = _shared_pdf(root, doc_id, recorded)
        except OSError:  # a cloud folder that is offline
            shared = None
        if shared is not None and shared.is_file():
            return PdfLocation(shared, 'shared', recorded)
    if recorded:
        mapped = Path(here(recorded))
        if mapped.is_file():
            return PdfLocation(mapped, 'library' if _inside(mapped, library_dir()) else 'recorded', recorded)
    names = [Path(recorded).name] if recorded else []
    names.append(f'{doc_id}.pdf')
    for name in dict.fromkeys(n for n in names if n):
        candidate = library_dir() / name
        if candidate.is_file():
            return PdfLocation(candidate, 'library', recorded)
    reason = (f'{recorded} does not exist (moved or deleted?)' if recorded
              else 'No PDF is recorded for this paper.')
    if root is None:
        reason += ' The paper repository (PAPERS_DIR) is not set or not reachable.'
    return PdfLocation(None, 'missing', recorded, reason)


def _inside(path: Path, folder: Path) -> bool:
    try:
        path.resolve().relative_to(folder.resolve())
        return True
    except (OSError, ValueError):
        return False


# ----------------------------------------------------------------------
# Library scan
# ----------------------------------------------------------------------


@dataclass
class ScannedPdf:
    path: str
    name: str
    location: str               # 'library' | 'shared'
    status: str
    size: int
    doc_id: str = ''
    duplicate_of: str = ''
    summaries: List[str] = field(default_factory=list)
    detail: str = ''

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def candidate_files(shared_root: Optional[Path] = None) -> List[tuple[Path, str]]:
    """(PDF, location) for every PDF in the library folder (recursively) and
    in the shared bibliography's paper folders (one level), shared first."""
    found: List[tuple[Path, str]] = []
    root = _shared_root(shared_root)
    if root is not None:  # first: originals win, library copies show up as their duplicates
        try:
            found += [(p, 'shared') for p in sorted(root.glob('*/*.pdf')) if p.is_file()]
        except OSError:
            pass
    library = library_dir()
    if library.is_dir():
        found += [(p, 'library') for p in sorted(library.rglob('*.pdf')) if p.is_file()]
    return found


def _index(entries: Iterable[Dict[str, Any]]):
    """content hash -> entry, and lower-cased doc_id / PDF stem -> entry."""
    from kb.catalog import doc_id_for

    by_hash: Dict[str, Dict[str, Any]] = {}
    by_name: Dict[str, Dict[str, Any]] = {}
    for entry in entries:
        parse = (entry.get('stages') or {}).get('parse') or {}
        digest = parse.get('content_hash') or ''
        if digest and not digest.startswith('legacy_'):
            by_hash.setdefault(digest, entry)
        doc_id = doc_id_for(entry.get('title', ''), parse.get('output_path'))
        entry['_doc_id'] = doc_id
        for name in (doc_id, Path(entry.get('source', '')).stem):
            if name:
                by_name.setdefault(name.casefold(), entry)
    return by_hash, by_name


def _completed(entry: Dict[str, Any]) -> bool:
    stages = entry.get('stages') or {}
    return all((stages.get(name) or {}).get('status') == 'completed' for name in ('parse', 'embed'))


def _summaries(entry: Dict[str, Any]) -> List[str]:
    output = ((entry.get('stages') or {}).get('parse') or {}).get('output_path') or ''
    folder = Path(here(output)).parent / 'summaries' if output else None
    return sorted(p.stem for p in folder.glob('*.json')) if folder and folder.is_dir() else []


def scan_library(entries: Optional[List[Dict[str, Any]]] = None, trashed: Optional[set] = None,
                 shared_root: Optional[Path] = None) -> Dict[str, Any]:
    """Every PDF on disk with its status against the catalog, counts per
    status, and the catalog papers whose PDF cannot be found."""
    from kb.catalog import get_catalog
    from scripts.ingest_jobs import _file_hash, safe_filename

    if entries is None or trashed is None:
        catalog = get_catalog()
        entries = catalog.load_sources() if entries is None else entries
        trashed = catalog.trashed_ids() if trashed is None else trashed
    by_hash, by_name = _index(entries)
    seen: Dict[str, str] = {}
    items: List[ScannedPdf] = []
    for path, location in candidate_files(shared_root):
        try:
            size, digest = path.stat().st_size, _file_hash(path)
        except OSError as exc:
            items.append(ScannedPdf(str(path), path.name, location, UNAVAILABLE, 0,
                                    detail=f'cannot be read ({exc.strerror or exc}); a cloud-only file must be downloaded first'))
            continue
        item = ScannedPdf(str(path), path.name, location, NEW, size, doc_id=safe_filename(path.stem))
        if digest in seen:
            item.status, item.duplicate_of = DUPLICATE, seen[digest]
            item.detail = f'same content as {Path(seen[digest]).name}'
        elif digest in by_hash:
            entry = by_hash[digest]
            item.doc_id = entry['_doc_id']
            item.status = (TRASHED if item.doc_id in trashed else PROCESSED if _completed(entry) else PENDING)
            item.summaries = _summaries(entry)
        elif (entry := by_name.get(item.doc_id.casefold()) or by_name.get(path.stem.casefold())) is not None:
            item.doc_id = entry['_doc_id']
            item.status = TRASHED if item.doc_id in trashed else MODIFIED
            item.detail = 'content differs from the parsed version'
            item.summaries = _summaries(entry)
        seen.setdefault(digest, str(path))
        items.append(item)
    counts = {status: sum(1 for i in items if i.status == status) for status in STATUSES}
    on_disk = {i.doc_id for i in items if i.status not in (DUPLICATE, UNAVAILABLE)}
    missing = missing_sources(entries, trashed, on_disk)
    return {'items': [i.to_dict() for i in items], 'counts': counts, 'missing': missing,
            'library_dir': str(library_dir()),
            'shared_bib_dir': str(_shared_root(shared_root) or '')}


def missing_sources(entries: List[Dict[str, Any]], trashed: set, on_disk: set) -> List[Dict[str, str]]:
    """Parsed papers (not in the trash) whose PDF is nowhere to be found."""
    missing = []
    for entry in entries:
        doc_id = entry.get('_doc_id') or ''
        if not doc_id or doc_id in trashed or doc_id in on_disk:
            continue
        if ((entry.get('stages') or {}).get('parse') or {}).get('status') != 'completed':
            continue
        if not Path(here(entry.get('source', ''))).is_file():
            missing.append({'doc_id': doc_id, 'source': entry.get('source', '')})
    return missing


def repath_source(doc_id: str, new_path: Path) -> bool:
    """Point a paper's catalog entry at ``new_path`` (e.g. the updated copy in
    the shared bibliography), so its next parse reads that file. Returns
    False when the paper has no entry."""
    from scripts.manifest_manager import ManifestManager

    manager = ManifestManager()
    old = (manager.catalog.source_for_doc(doc_id) or {}).get('source')
    entry = manager.get_entry(here(old)) if old else None
    if entry is None:
        return False
    if Path(here(old)).resolve() == new_path.resolve():
        return True
    entry.data['source'] = str(new_path)
    manager.save()
    manager.catalog.delete_sources([old])
    return True

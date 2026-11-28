"""Database maintenance behind ``kb db``: status, consistency check and
repair, backup / restore, migrations, import from the legacy checkout,
export, vacuum, collection admin and record inspection.

The stores it looks after:

    DATA_DIR/catalog.db                 sources (stages), paper status, jobs, events
    vector_db/chroma/                   Chroma collections (vectors)
    vector_db/keyword_index.sqlite3     BM25 keyword index (derived from Chroma)
    output/<group>/<doc_id>/            parsed papers, summaries, facets
    bib/articles/                       PDFs

Commands that change data refuse to run while the web server is running
(it holds the same stores), except ``backup``, which asks the server to hold
its jobs while copying.
"""

from __future__ import annotations

import csv
import io
import json
import shutil
import sqlite3
import tempfile
import zipfile
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional

from kb.catalog import get_catalog
from kb.config import ROOT_DIR, get_settings, library_dir

OUTPUT_DIR = ROOT_DIR / 'output'
PDF_DIR = library_dir()
CONFIG_FILES = ('static/json/paper_metadata.json', 'static/json/facet_aliases.json')
CONVERSATIONS = 'logs/conversations'


def _chroma_dir() -> Path:
    from scripts.vectorstore import DEFAULT_CHROMA_DIR, resolve_chroma_dir

    return resolve_chroma_dir(DEFAULT_CHROMA_DIR)


def _size(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    return sum(p.stat().st_size for p in path.rglob('*') if p.is_file()) if path.is_dir() else 0


def _where(doc_ids: Iterable[str]) -> dict:
    ids = sorted(doc_ids)
    return {'$or': [{'doc_id': {'$in': ids}}, {'document': {'$in': ids}}]}


def parsed_papers() -> Dict[str, Path]:
    """doc_id -> processed/document.json for every parsed paper on disk."""
    return {path.parent.parent.name: path for path in sorted(OUTPUT_DIR.glob('*/*/processed/document.json'))}


def collection_doc_ids(collection) -> Dict[str, int]:
    """doc_id -> record count in a Chroma collection (metadata only)."""
    counts: Dict[str, int] = {}
    total = collection.count()
    for offset in range(0, total, 5000):
        for meta in collection.get(include=['metadatas'], limit=5000, offset=offset)['metadatas']:
            key = (meta or {}).get('doc_id') or (meta or {}).get('document') or ''
            counts[key] = counts.get(key, 0) + 1
    return counts


# ----------------------------------------------------------------------
# status
# ----------------------------------------------------------------------


def status() -> Dict[str, Any]:
    from scripts.keyword_index import get_index, index_path
    from scripts.vectorstore import DEFAULT_COLLECTION, DEFAULT_SUMMARY_COLLECTION, embedding_signature, get_client

    catalog = get_catalog()
    index = get_index()
    collections = []
    for collection in get_client().list_collections():
        collections.append({
            'name': collection.name, 'records': collection.count(),
            'embedding': (collection.metadata or {}).get('embedding') or 'ollama:bge-m3 (untagged)',
            'keyword_records': index.count(collection.name),
            'active': collection.name in (DEFAULT_COLLECTION, DEFAULT_SUMMARY_COLLECTION),
        })
    sources = catalog.load_sources()
    stages = {
        'parsed': sum(((s.get('stages') or {}).get('parse') or {}).get('status') == 'completed' for s in sources),
        'embedded': sum(((s.get('stages') or {}).get('embed') or {}).get('status') == 'completed' for s in sources),
        'summarized': sum(any(x.get('status') == 'completed' for x in (s.get('stages') or {}).get('summarize') or [])
                          for s in sources),
    }
    from kb.library import trash_dir

    backups = sorted(backup_dir().glob('kb-backup-*.zip'))
    return {
        'catalog': {'path': str(catalog.path), 'schema': catalog.version, 'bytes': _size(catalog.path),
                    'sources': len(sources), **stages, 'trashed': len(catalog.trashed_ids()),
                    'jobs': catalog._db.execute('SELECT COUNT(*) FROM jobs').fetchone()[0]},
        'collections': collections,
        'embedding': embedding_signature(),
        'keyword_index': {'path': str(index_path()), 'bytes': _size(index_path())},
        'disk': {'chroma': _size(_chroma_dir()), 'output': _size(OUTPUT_DIR), 'pdfs': _size(PDF_DIR),
                 'trash': _size(trash_dir())},
        'papers_on_disk': len(parsed_papers()),
        'last_backup': backups[-1].name if backups else None,
    }


# ----------------------------------------------------------------------
# check / fix
# ----------------------------------------------------------------------


@dataclass
class Issue:
    kind: str
    message: str
    fixable: bool = False
    doc_ids: List[str] = field(default_factory=list)
    detail: Dict[str, Any] = field(default_factory=dict)
    fixed: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


def check(fix: bool = False, log: Callable[[str], None] = lambda message: None) -> List[Issue]:
    """Consistency between the catalog, Chroma, the keyword index and the files.
    ``fix`` applies only safe repairs: delete records of papers that exist
    nowhere else, reconcile the keyword index, reset stage flags whose output
    is missing (the next run redoes the stage)."""
    from scripts.keyword_index import get_index
    from scripts.manifest_manager import ManifestManager
    from scripts.vectorstore import (DEFAULT_COLLECTION, DEFAULT_SUMMARY_COLLECTION, check_embedding_space,
                                     get_client)
    from kb.library import trash_dir, _trash_record

    catalog = get_catalog()
    issues: List[Issue] = foreign_paths(fix)  # first: later checks rely on paths of this checkout
    on_disk = parsed_papers()
    trashed = catalog.trashed_ids()
    index = get_index()

    for collection in get_client().list_collections():
        name = collection.name
        try:
            check_embedding_space(collection)
        except ValueError as exc:
            issues.append(Issue('embedding_mismatch', str(exc), detail={'collection': name}))
        try:
            counts = collection_doc_ids(collection)
        except Exception as exc:  # e.g. a corrupted hnsw segment
            issues.append(Issue('chroma_error', f'{name}: cannot be read ({exc}). Restore a backup or rebuild it '
                                                'with `kb reindex`.', detail={'collection': name}))
            continue
        if name not in (DEFAULT_COLLECTION, DEFAULT_SUMMARY_COLLECTION):
            continue  # legacy collections are keyed by title, not doc_id
        orphans = sorted(d for d in counts if d not in on_disk and d not in trashed)
        if orphans:
            issue = Issue('orphan_records', f'{name}: {sum(counts[d] for d in orphans)} records of '
                                            f'{len(orphans)} paper(s) with no parsed files and not in the trash',
                          fixable=True, doc_ids=orphans, detail={'collection': name})
            if fix:
                collection.delete(where=_where(orphans))
                index.remove_documents(name, orphans)
                issue.fixed = True
            issues.append(issue)
        if name == DEFAULT_COLLECTION:
            missing = sorted(d for d, path in on_disk.items()
                             if d not in counts and d not in trashed and _parsed_ok(path))
            hashes = {d: _content_hash(on_disk[d]) for d in on_disk if d not in trashed}
            for doc_id in list(missing):
                twin = next((d for d, h in hashes.items()
                             if d != doc_id and h and h == hashes.get(doc_id) and d in counts), None)
                if twin:  # skipped on purpose by the duplicate guard
                    missing.remove(doc_id)
                    issues.append(Issue('duplicate_paper', f'{doc_id} is the same PDF as {twin}: only {twin} is '
                                                           'searchable, but both count in the inventory '
                                                           f'(remove one: `kb papers rm {doc_id}`)',
                                        doc_ids=[doc_id, twin]))
            if missing:
                issues.append(Issue('not_embedded', f'{len(missing)} parsed paper(s) have no search records '
                                                    f'(run `kb jobs run <id> --action embed`)', doc_ids=missing))
            keyword = index.count(name)
            if keyword != collection.count():
                issue = Issue('keyword_index_mismatch', f'{name}: keyword index has {keyword} records, Chroma '
                                                        f'{collection.count()}', fixable=True,
                              detail={'collection': name})
                if fix:
                    added, removed = index.sync(name, collection)
                    issue.fixed, issue.detail = True, {**issue.detail, 'added': added, 'removed': removed}
                issues.append(issue)

    manager = ManifestManager()
    reset = []
    for entry in manager.entries:
        output = entry.get_parse_output_path()
        if entry.is_parse_completed() and (not output or not Path(output).is_file()):
            doc_id = Path(output).parent.parent.name if output else entry.title
            if doc_id in trashed:
                continue
            reset.append(doc_id)
            if fix:
                entry.data['stages']['parse']['status'] = 'not_started'
                entry.data['stages']['embed']['status'] = 'not_started'
        if entry.source_type == 'file' and not Path(entry.source).is_file() and \
                (Path(output).parent.parent.name if output else '') not in trashed:
            issues.append(Issue('missing_pdf', f'{entry.title}: PDF not found at {entry.source}',
                                doc_ids=[entry.title]))
    if reset:
        issues.append(Issue('stale_stage', f'{len(reset)} source(s) marked parsed but their document.json is missing',
                            fixable=True, doc_ids=reset, fixed=fix))
        if fix:
            manager.save()

    stale = []
    for doc_id, path in on_disk.items():
        facets_file = path.parent / 'facets.json'
        if not facets_file.is_file():
            continue
        try:
            stored = json.loads(facets_file.read_text(encoding='utf-8')).get('content_hash')
            current = json.loads(path.read_text(encoding='utf-8')).get('content_hash')
        except (OSError, ValueError):
            continue
        if stored and current and stored != current:
            stale.append(doc_id)
    if stale:
        issues.append(Issue('stale_facets', f'{len(stale)} paper(s) changed since their inventory was extracted '
                                            '(run `kb jobs run <ids> --action facets`)', doc_ids=stale))

    for doc_id in sorted(trashed):
        if not _trash_record(doc_id):
            issues.append(Issue('trash_missing', f'{doc_id} is marked trashed but has no trash folder',
                                doc_ids=[doc_id]))
    folders = {p.name.rsplit('-', 1)[0] for p in trash_dir().glob('*-*') if p.is_dir()} if trash_dir().is_dir() else set()
    for doc_id in sorted(folders - trashed):
        issues.append(Issue('trash_unlisted', f'trash folder for {doc_id} but the paper is not marked trashed '
                                              '(restore or delete the folder by hand)', doc_ids=[doc_id]))
    if fix and any(i.fixed for i in issues):
        catalog.log_event('db_check_fix', fixed=[i.kind for i in issues if i.fixed])
        from scripts.retrieval import reset_retrievers

        reset_retrievers()
    for issue in issues:
        log(f"{'fixed' if issue.fixed else 'found'}: {issue.message}")
    return issues


def _content_hash(path: Path) -> str:
    try:
        return json.loads(path.read_text(encoding='utf-8')).get('content_hash') or ''
    except (OSError, ValueError):
        return ''


def _parsed_ok(path: Path) -> bool:
    try:
        return json.loads(path.read_text(encoding='utf-8')).get('status') != 'error'
    except (OSError, ValueError):
        return False



# ----------------------------------------------------------------------
# Paths of another copy of the project
# ----------------------------------------------------------------------

_PATH_KEYS = ('source', 'local_path', 'pdf_path', 'article_path', 'output_path', 'json_path', 'article_dir')


def _foreign(value: Any) -> bool:
    from kb.paths import equivalent, inside

    return isinstance(value, str) and bool(value) and not inside(value) and equivalent(value) is not None \
        and equivalent(value).exists()


def _repath_value(value: Any) -> Any:
    """Every stored path inside a JSON value mapped to this checkout."""
    from kb.paths import here

    if isinstance(value, dict):
        return {k: (here(v) if k in _PATH_KEYS and isinstance(v, str) else _repath_value(v)) for k, v in value.items()}
    if isinstance(value, list):
        return [_repath_value(v) for v in value]
    return value


def foreign_paths(fix: bool = False) -> List[Issue]:
    """Stored paths that point into another copy of the project (e.g. the
    checkout this one was made from): catalog entries, document.json files
    and vector records. ``fix`` rewrites them to this checkout and merges
    catalog entries that are then the same PDF (keeping the processed one)."""
    from kb.paths import here
    from scripts.fileio import atomic_write_text
    from scripts.keyword_index import get_index
    from scripts.manifest_manager import ManifestEntry
    from scripts.vectorstore import DEFAULT_COLLECTION, DEFAULT_SUMMARY_COLLECTION, get_client

    issues: List[Issue] = []
    catalog = get_catalog()

    # Catalog entries.
    sources = catalog.load_sources()
    foreign = [e for e in sources if any(_foreign(v) for v in _walk_paths(e))]
    if foreign:
        by_pdf: Dict[str, List[dict]] = defaultdict(list)
        for entry in sources:
            by_pdf[here(entry.get('source', ''))].append(entry)
        duplicates = {key: group for key, group in by_pdf.items() if len(group) > 1}
        issue = Issue('foreign_paths_catalog', f'{len(foreign)} catalog entr(ies) point into another copy of the project'
                                               f'{f"; {len(duplicates)} PDF(s) are listed twice" if duplicates else ""}',
                      fixable=True, doc_ids=[e.get('title', '') for e in foreign])
        if fix:
            def progress(entry: dict) -> tuple:
                e = ManifestEntry(entry)
                return (e.is_parse_completed(), e.is_embed_completed(), len(e.get_all_summaries()))

            keep = [max(group, key=progress) for group in by_pdf.values()]
            drop = [e['source'] for group in by_pdf.values() for e in group if not any(e is k for k in keep)]
            catalog.delete_sources(drop)
            catalog.delete_sources([e['source'] for e in keep if here(e['source']) != e['source']])
            catalog.save_sources((seq, _repath_value(entry)) for seq, entry in enumerate(keep))
            issue.fixed = True
            issue.detail = {'merged': len(drop)}
        issues.append(issue)

    # document.json files.
    stale_documents = []
    for doc_id, path in parsed_papers().items():
        try:
            data = json.loads(path.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            continue
        if any(_foreign(v) for v in _walk_paths(data)):
            stale_documents.append((doc_id, path, data))
    if stale_documents:
        issue = Issue('foreign_paths_documents', f'{len(stale_documents)} document.json file(s) point into another '
                                                 'copy of the project', fixable=True,
                      doc_ids=[d for d, _, _ in stale_documents])
        if fix:
            for doc_id, path, data in stale_documents:
                data = _repath_value(data)
                if isinstance(data.get('paths'), dict):
                    data['paths']['article_dir'] = str(path.parent.parent)
                atomic_write_text(path, json.dumps(data, ensure_ascii=False, indent=2))
            issue.fixed = True
        issues.append(issue)

    # Vector records (then the keyword index, which copies their metadata).
    for name in (DEFAULT_COLLECTION, DEFAULT_SUMMARY_COLLECTION):
        try:
            collection = get_client().get_collection(name)
        except Exception:
            continue
        stale_ids, new_metas = [], []
        total = collection.count()
        for offset in range(0, total, 2000):
            got = collection.get(include=['metadatas'], limit=2000, offset=offset)
            for record_id, meta in zip(got['ids'], got['metadatas']):
                if meta and any(_foreign(meta.get(k)) for k in _PATH_KEYS):
                    stale_ids.append(record_id)
                    new_metas.append(_repath_value(meta))
        if not stale_ids:
            continue
        issue = Issue('foreign_paths_records', f'{name}: {len(stale_ids)} record(s) point into another copy of '
                                               'the project', fixable=True, detail={'collection': name})
        if fix:
            for start in range(0, len(stale_ids), 500):
                collection.update(ids=stale_ids[start:start + 500], metadatas=new_metas[start:start + 500])
            index = get_index()
            index.drop_collection(name)
            index.sync(name, collection)
            issue.fixed = True
        issues.append(issue)
    if fix and any(i.fixed for i in issues):
        catalog.log_event('repath', fixed=[i.kind for i in issues if i.fixed])
    return issues


def _walk_paths(value: Any):
    """Every string stored under a path key, at any depth."""
    if isinstance(value, dict):
        for key, item in value.items():
            if key in _PATH_KEYS and isinstance(item, str):
                yield item
            else:
                yield from _walk_paths(item)
    elif isinstance(value, list):
        for item in value:
            yield from _walk_paths(item)


# ----------------------------------------------------------------------
# backup / restore
# ----------------------------------------------------------------------


def backup_dir() -> Path:
    return get_settings().data_dir / 'backups'


def _sqlite_copy(source: Path, target: Path) -> None:
    """A consistent copy of a live SQLite file (online backup API)."""
    src = sqlite3.connect(str(source))
    dst = sqlite3.connect(str(target))
    try:
        src.backup(dst)
    finally:
        dst.close()
        src.close()


def backup(target: Optional[Path] = None, with_output: bool = False) -> Path:
    """Zip of the catalog, Chroma, keyword index, config JSONs and saved chats
    (``with_output``: also the parsed papers). Pause writers first."""
    from scripts.keyword_index import index_path

    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    target = Path(target or backup_dir() / f'kb-backup-{stamp}.zip')
    target.parent.mkdir(parents=True, exist_ok=True)
    catalog = get_catalog()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        _sqlite_copy(catalog.path, tmp / 'catalog.db')
        if index_path().is_file():
            _sqlite_copy(index_path(), tmp / 'keyword_index.sqlite3')
        manifest = {'created_at': stamp, 'catalog_schema': catalog.version, 'with_output': with_output,
                    'chroma_dir': str(_chroma_dir())}
        with zipfile.ZipFile(target, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
            archive.writestr('backup.json', json.dumps(manifest, indent=1))
            archive.write(tmp / 'catalog.db', 'data/catalog.db')
            if (tmp / 'keyword_index.sqlite3').is_file():
                archive.write(tmp / 'keyword_index.sqlite3', 'vector_db/keyword_index.sqlite3')
            for path in sorted(_chroma_dir().rglob('*')):
                if path.is_file():
                    archive.write(path, f'vector_db/chroma/{path.relative_to(_chroma_dir()).as_posix()}')
            for name in CONFIG_FILES:
                if (ROOT_DIR / name).is_file():
                    archive.write(ROOT_DIR / name, name)
            for path in sorted((ROOT_DIR / CONVERSATIONS).glob('*.json')):
                archive.write(path, f'{CONVERSATIONS}/{path.name}')
            if with_output:
                for path in sorted(OUTPUT_DIR.rglob('*')):
                    if path.is_file():
                        archive.write(path, path.relative_to(ROOT_DIR).as_posix())
    catalog.log_event('backup', path=str(target), bytes=target.stat().st_size)
    return target


def restore(archive_path: Path) -> Path:
    """Replace the stores with a backup; the current ones are moved aside to
    ``DATA_DIR/backups/pre-restore-<time>/`` first. The server must be stopped."""
    import gc

    from kb.catalog import close_all
    from scripts.keyword_index import close_all as close_indexes, index_path
    from scripts.retrieval import reset_retrievers
    from scripts.vectorstore import reset_client

    archive_path = Path(archive_path)
    if not zipfile.is_zipfile(archive_path):
        raise ValueError(f'{archive_path} is not a kb backup.')
    with zipfile.ZipFile(archive_path) as archive:
        names = archive.namelist()
        if 'backup.json' not in names or 'data/catalog.db' not in names:
            raise ValueError(f'{archive_path} is not a kb backup.')
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
        aside = backup_dir() / f'pre-restore-{stamp}'
        aside.mkdir(parents=True)
        close_all()
        close_indexes()
        reset_retrievers()
        reset_client(str(_chroma_dir()))
        gc.collect()  # Windows: release the file handles before moving the files
        current = {'data/catalog.db': get_settings().data_dir / 'catalog.db',
                   'vector_db/keyword_index.sqlite3': index_path(), 'vector_db/chroma': _chroma_dir()}
        moved: List[tuple] = []
        try:
            for relative, path in current.items():
                if path.exists():
                    parked = aside / relative.replace('/', '__')
                    shutil.move(str(path), str(parked))
                    moved.append((parked, path))
        except OSError as exc:  # a store is in use: put back what was moved, change nothing
            for parked, path in reversed(moved):
                shutil.move(str(parked), str(path))
            shutil.rmtree(aside, ignore_errors=True)
            raise RuntimeError(f'Cannot restore: {exc}. Stop the web server and any other kb process '
                               'that uses the stores, then try again.') from exc
        for name in names:
            if name == 'backup.json' or name.endswith('/'):
                continue
            if name == 'data/catalog.db':
                destination = current['data/catalog.db']
            elif name.startswith('vector_db/'):
                destination = _chroma_dir().parent / name[len('vector_db/'):]
            else:
                destination = ROOT_DIR / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(name) as source, open(destination, 'wb') as out:
                shutil.copyfileobj(source, out)
    get_catalog().log_event('restore', path=str(archive_path), previous=str(aside))
    return aside


# ----------------------------------------------------------------------
# import from the legacy checkout (Phase 0 bootstrap / re-sync)
# ----------------------------------------------------------------------


def _repath(value: Any, old: Path, new: Path) -> Any:
    """Paths of the other checkout -> this checkout, inside any JSON value."""
    text = json.dumps(value).replace(str(old).replace('\\', '\\\\'), str(new).replace('\\', '\\\\'))
    return json.loads(text)


def import_legacy(source_root: Path, update: bool = False, dry_run: bool = False,
                  log: Callable[[str], None] = print, papers: Optional[List[str]] = None) -> Dict[str, int]:
    """Bring papers from another checkout of this project (e.g. the version
    in use before this one) into this one: parsed outputs, PDFs, manifest
    entries, metadata/alias JSONs, saved chats, and the vector records of the
    imported papers (copied from its Chroma, no re-embedding). Papers already
    here are kept unless ``update``; ``papers`` limits the import to those
    doc_ids; papers in the trash here are never brought back (nor their PDFs);
    ``dry_run`` only counts. Nothing in ``source_root`` changes. Manifest entries are matched by PDF file name,
    so entries that still point at the other checkout are not duplicated."""
    import chromadb

    from scripts.keyword_index import get_index
    from scripts.manifest_manager import ManifestEntry, ManifestManager
    from scripts.vectorstore import DEFAULT_COLLECTION, DEFAULT_SUMMARY_COLLECTION, get_collection

    source_root = Path(source_root).resolve()
    if source_root == ROOT_DIR.resolve():
        raise ValueError('That is this checkout.')
    if not (source_root / 'output').is_dir():
        raise ValueError(f'{source_root} has no output/ folder: not a checkout of this project.')
    report = {'papers': 0, 'pdfs': 0, 'sources': 0, 'records': 0, 'conversations': 0}
    present = parsed_papers()
    trashed = get_catalog().trashed_ids()
    wanted = set(papers) if papers else None

    def skipped(doc_id: str) -> bool:
        return doc_id in trashed or (wanted is not None and doc_id not in wanted)

    imported: List[str] = []
    replaced: List[str] = []
    for document in sorted((source_root / 'output').glob('*/*/processed/document.json')):
        article = document.parent.parent
        if skipped(article.name) or (article.name in present and not update):
            continue
        if article.name in present:
            replaced.append(article.name)
        imported.append(article.name)
        if not dry_run:
            target = OUTPUT_DIR / article.parent.name / article.name
            if target.exists():
                shutil.rmtree(target)
            shutil.copytree(article, target)
            copied = target / 'processed' / 'document.json'
            copied.write_text(json.dumps(_repath(json.loads(copied.read_text(encoding='utf-8')), source_root, ROOT_DIR),
                                         ensure_ascii=False, indent=2), encoding='utf-8')
    report['papers'] = len(imported)

    for pdf in sorted((source_root / 'bib' / 'articles').glob('*.pdf')):
        if not skipped(pdf.stem) and not (PDF_DIR / pdf.name).exists():
            report['pdfs'] += 1
            if not dry_run:
                PDF_DIR.mkdir(parents=True, exist_ok=True)
                shutil.copy2(pdf, PDF_DIR / pdf.name)

    legacy_manifest = source_root / 'static' / 'json' / 'manifest.json'
    if legacy_manifest.is_file():
        manager = ManifestManager()
        known = {Path(e.source).name.casefold(): e for e in manager.entries}
        data = json.loads(legacy_manifest.read_text(encoding='utf-8'))
        for raw in data.get('entries', []) if isinstance(data, dict) else data:
            entry = ManifestEntry(_repath(raw, source_root, ROOT_DIR))
            existing = known.get(Path(entry.source).name.casefold())
            output = entry.get_parse_output_path() or ''
            doc_id = Path(output).parent.parent.name if output else Path(entry.source).stem
            if skipped(doc_id) or skipped(Path(entry.source).stem):
                continue
            if existing is not None and not update:
                continue
            report['sources'] += 1
            if dry_run:
                continue
            if existing is not None:
                existing.data.clear()
                existing.data.update(entry.data)
            else:
                manager.entries.append(entry)
        if not dry_run:
            manager.save()

    for chat in sorted((source_root / CONVERSATIONS).glob('*.json')):
        if chat.name != 'index.json' and not (ROOT_DIR / CONVERSATIONS / chat.name).exists():
            report['conversations'] += 1
            if not dry_run:
                (ROOT_DIR / CONVERSATIONS).mkdir(parents=True, exist_ok=True)
                shutil.copy2(chat, ROOT_DIR / CONVERSATIONS / chat.name)

    legacy_chroma = source_root / 'vector_db' / 'chroma'
    if imported and legacy_chroma.is_dir():
        legacy = chromadb.PersistentClient(path=str(legacy_chroma))
        for name in (DEFAULT_COLLECTION, DEFAULT_SUMMARY_COLLECTION):
            try:
                old = legacy.get_collection(name)
            except Exception:
                continue
            got = old.get(where=_where(imported), include=['embeddings', 'documents', 'metadatas'])
            report['records'] += len(got['ids'])
            if dry_run or not got['ids']:
                continue
            metadatas = _repath(got['metadatas'], source_root, ROOT_DIR)
            new = get_collection(name)
            if replaced:  # records of the older copy here (ids may differ)
                new.delete(where=_where(replaced))
            for start in range(0, len(got['ids']), 500):
                new.upsert(ids=got['ids'][start:start + 500],
                           embeddings=[list(e) for e in got['embeddings'][start:start + 500]],
                           documents=got['documents'][start:start + 500], metadatas=metadatas[start:start + 500])
            get_index().sync(name, new)

    if dry_run:
        return report
    for name in CONFIG_FILES:  # hand-made entries here win over the other checkout's
        src, dst = source_root / name, ROOT_DIR / name
        if src.is_file():
            merged = {**json.loads(src.read_text(encoding='utf-8')),
                      **(json.loads(dst.read_text(encoding='utf-8')) if dst.is_file() else {})}
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text(json.dumps(merged, ensure_ascii=False, indent=2), encoding='utf-8')
    if report['conversations']:
        log('Saved chats were copied; restart the server to see them in the sidebar.')
    get_catalog().log_event('import_legacy', source=str(source_root), **report)
    return report


# ----------------------------------------------------------------------
# export / vacuum / inspect / collections
# ----------------------------------------------------------------------


def paper_records(doc_ids: Optional[List[str]] = None) -> List[Dict[str, Any]]:
    """Metadata of papers for export: title, authors, year, ids, venue, stages."""
    from scripts.embedding_stage import load_document

    catalog = get_catalog()
    sources = {}
    for entry in catalog.load_sources():
        output = ((entry.get('stages') or {}).get('parse') or {}).get('output_path') or ''
        if output:
            sources[Path(output).parent.parent.name] = entry
    trashed = catalog.trashed_ids()
    rows = []
    for doc_id, path in parsed_papers().items():
        if doc_id in trashed or (doc_ids and doc_id not in doc_ids) or not _parsed_ok(path):
            continue
        try:
            meta = load_document(str(path)).get('_metadata') or {}
        except Exception:
            meta = {}
        stages = (sources.get(doc_id) or {}).get('stages') or {}
        rows.append({
            'doc_id': doc_id, 'title': meta.get('title') or doc_id, 'authors': meta.get('authors') or [],
            'year': meta.get('year'), 'venue': meta.get('venue') or '', 'doi': meta.get('doi') or '',
            'arxiv_id': meta.get('arxiv_id') or '', 'code_urls': meta.get('code_urls') or [],
            'pdf': (sources.get(doc_id) or {}).get('source', ''),
            'summaries': sorted(s.get('kind') for s in stages.get('summarize') or [] if s.get('status') == 'completed'),
        })
    return rows


def _bibtex_key(row: Dict[str, Any]) -> str:
    import re

    surname = (row['authors'][0].split()[-1] if row['authors'] else row['doc_id'])
    word = next((w for w in re.findall(r'[A-Za-z]+', row['title']) if len(w) > 3), 'paper')
    return re.sub(r'[^A-Za-z0-9]', '', f"{surname}{row.get('year') or ''}{word}").lower()


def export(rows: List[Dict[str, Any]], fmt: str) -> str:
    if fmt == 'json':
        return json.dumps(rows, ensure_ascii=False, indent=2)
    if fmt == 'csv':
        buffer = io.StringIO()
        writer = csv.DictWriter(buffer, fieldnames=['doc_id', 'title', 'authors', 'year', 'venue', 'doi', 'arxiv_id',
                                                    'code_urls', 'summaries', 'pdf'])
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, 'authors': '; '.join(row['authors']), 'code_urls': ' '.join(row['code_urls']),
                             'summaries': ' '.join(row['summaries'])})
        return buffer.getvalue()
    if fmt == 'bibtex':
        entries = []
        for row in rows:
            fields = {'title': row['title'], 'author': ' and '.join(row['authors']), 'year': row.get('year') or '',
                      'journal' if row.get('venue') else 'note': row.get('venue') or row['doc_id'],
                      'doi': row.get('doi'), 'eprint': row.get('arxiv_id'),
                      'archiveprefix': 'arXiv' if row.get('arxiv_id') else '', 'url': (row['code_urls'] or [''])[0]}
            body = ',\n'.join(f'  {k} = {{{v}}}' for k, v in fields.items() if v)
            entries.append(f"@article{{{_bibtex_key(row)},\n{body}\n}}")
        return '\n\n'.join(entries) + '\n'
    raise ValueError('format must be json, csv or bibtex')


def vacuum() -> Dict[str, int]:
    from scripts.keyword_index import get_index

    sizes = {}
    for name, db in (('catalog', get_catalog()), ('keyword_index', get_index())):
        before = _size(db.path)
        with db._lock:
            db._db.execute('VACUUM')
            db._db.execute('ANALYZE')
        sizes[name] = before - _size(db.path)
    return sizes


def inspect(doc_id: str, limit: int = 20) -> Dict[str, Any]:
    from scripts.vectorstore import get_client

    result = {'doc_id': doc_id, 'collections': {}}
    for collection in get_client().list_collections():
        got = collection.get(where=_where([doc_id]), include=['metadatas', 'documents'])
        if not got['ids']:
            continue
        result['collections'][collection.name] = {
            'records': len(got['ids']),
            'sample': [{'id': i, 'type': (m or {}).get('type'), 'section': (m or {}).get('section', ''),
                        'pages': (m or {}).get('pages', ''), 'chars': len(d or '')}
                       for i, m, d in list(zip(got['ids'], got['metadatas'], got['documents']))[:limit]],
            'metadata': {k: v for k, v in (got['metadatas'][0] or {}).items()
                         if k in ('paper_title', 'year', 'authors', 'pdf_path', 'article_path', 'content_hash')},
        }
    return result


def drop_collection(name: str, force: bool = False) -> int:
    from scripts.keyword_index import get_index
    from scripts.vectorstore import DEFAULT_COLLECTION, DEFAULT_SUMMARY_COLLECTION, get_client

    if name in (DEFAULT_COLLECTION, DEFAULT_SUMMARY_COLLECTION) and not force:
        raise ValueError(f'{name} is the active collection (DEFAULT_COLLECTION / DEFAULT_SUMMARY_COLLECTION); '
                         'pass --force to drop it anyway.')
    client = get_client()
    records = client.get_collection(name).count()
    client.delete_collection(name)
    get_index().drop_collection(name)
    get_catalog().log_event('collection_dropped', collection=name, records=records)
    return records


def rename_collection(old: str, new: str) -> None:
    from scripts.keyword_index import get_index
    from scripts.vectorstore import get_client

    get_client().get_collection(old).modify(name=new)
    index = get_index()
    with index._lock:
        index._db.execute('UPDATE chunks SET collection = ? WHERE collection = ?', (new, old))
        index._db.execute('UPDATE papers SET collection = ? WHERE collection = ?', (new, old))
    get_catalog().log_event('collection_renamed', old=old, new=new)

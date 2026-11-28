"""The catalog: one SQLite database for the library's own state.

``DATA_DIR/catalog.db`` (WAL mode, safe to use from the web server and CLI
processes at the same time) holds:

- ``sources``  every PDF the pipeline knows and its stage record (parse,
               embed, summaries), what ``static/json/manifest.json`` held;
               used through ``scripts.manifest_manager.ManifestManager``.
- ``papers``   per-paper state that is not derived from the index, e.g.
               ``status`` = active | trashed.
- ``jobs``, ``events``  ingestion jobs and an audit log (used by the job
               scheduler and paper deletion).

Search data (chunk text for keyword search) lives next to the vector store
instead (``scripts/keyword_index.py``): it is derived and rebuildable.
"""

from __future__ import annotations

import json
import re
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from kb.config import get_settings

CATALOG_FILE = 'catalog.db'

# Each step upgrades the schema by one version (PRAGMA user_version): a list of statements.
MIGRATIONS: List[List[str]] = [
    [
        """CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT)""",
        """CREATE TABLE sources (
    source      TEXT PRIMARY KEY,
    seq         INTEGER NOT NULL,
    source_type TEXT,
    title       TEXT,
    doc_id      TEXT,
    data        TEXT NOT NULL,          -- the manifest entry (stages) as JSON
    updated_at  TEXT
)""",
        """CREATE INDEX sources_doc_id ON sources(doc_id)""",
        """CREATE TABLE papers (
    doc_id     TEXT PRIMARY KEY,
    status     TEXT NOT NULL DEFAULT 'active',   -- active | trashed
    trashed_at TEXT,
    added_at   TEXT,
    updated_at TEXT
)""",
        """CREATE TABLE jobs (
    id         TEXT PRIMARY KEY,
    status     TEXT NOT NULL,
    data       TEXT NOT NULL,
    created_at TEXT,
    updated_at TEXT
)""",
        """CREATE TABLE events (
    id      INTEGER PRIMARY KEY,
    at      TEXT NOT NULL,
    kind    TEXT NOT NULL,
    doc_id  TEXT,
    detail  TEXT
)""",
    ],
]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec='seconds').replace('+00:00', 'Z')


def connect(path: Path | str) -> sqlite3.Connection:
    """A connection tuned for several processes sharing one file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(str(path), timeout=30, check_same_thread=False, isolation_level=None)
    connection.row_factory = sqlite3.Row
    connection.execute('PRAGMA journal_mode=WAL')
    connection.execute('PRAGMA synchronous=NORMAL')
    connection.execute('PRAGMA busy_timeout=30000')
    return connection


def migrate(connection: sqlite3.Connection, migrations: List[List[str]]) -> int:
    """Apply the missing migrations; returns the schema version."""
    version = connection.execute('PRAGMA user_version').fetchone()[0]
    for number, statements in enumerate(migrations[version:], start=version + 1):
        connection.execute('BEGIN IMMEDIATE')
        try:
            for statement in statements:
                connection.execute(statement)
            connection.execute(f'PRAGMA user_version={number}')
            connection.execute('COMMIT')
        except Exception:
            connection.execute('ROLLBACK')
            raise
        version = number
    return version


def doc_id_for(title: str, output_path: Optional[str] = None) -> str:
    """The paper id a source is parsed into: the article folder name, else
    the safe form of its title (same rule as pdf_helpers.safe_filename)."""
    if output_path:
        return Path(output_path).parent.parent.name
    return re.sub(r'[^A-Za-z0-9._-]+', '_', title or '').strip('_') or 'document'


class Catalog:
    def __init__(self, path: Path | str):
        self.path = Path(path)
        self._lock = threading.RLock()
        self._db = connect(self.path)
        self.version = migrate(self._db, MIGRATIONS)

    def close(self) -> None:
        with self._lock:
            self._db.close()

    # -- meta ------------------------------------------------------------

    def get_meta(self, key: str) -> Optional[str]:
        with self._lock:
            row = self._db.execute('SELECT value FROM meta WHERE key = ?', (key,)).fetchone()
        return row['value'] if row else None

    def set_meta(self, key: str, value: str) -> None:
        with self._lock:
            self._db.execute('INSERT INTO meta(key, value) VALUES (?, ?) '
                             'ON CONFLICT(key) DO UPDATE SET value = excluded.value', (key, value))

    # -- sources (the pipeline manifest) -----------------------------------

    def load_sources(self) -> List[Dict[str, Any]]:
        with self._lock:
            rows = self._db.execute('SELECT data FROM sources ORDER BY seq').fetchall()
        return [json.loads(row['data']) for row in rows]

    def save_sources(self, entries: Iterable[tuple[int, Dict[str, Any]]]) -> int:
        """Upsert (seq, entry dict) pairs in one transaction; returns how many."""
        now = utc_now()
        count = 0
        with self._lock:
            self._db.execute('BEGIN IMMEDIATE')
            try:
                for seq, entry in entries:
                    parse = (entry.get('stages') or {}).get('parse') or {}
                    self._db.execute(
                        'INSERT INTO sources(source, seq, source_type, title, doc_id, data, updated_at) '
                        'VALUES (?, ?, ?, ?, ?, ?, ?) ON CONFLICT(source) DO UPDATE SET seq = excluded.seq, '
                        'source_type = excluded.source_type, title = excluded.title, doc_id = excluded.doc_id, '
                        'data = excluded.data, updated_at = excluded.updated_at',
                        (entry.get('source', ''), seq, entry.get('source_type'), entry.get('title'),
                         doc_id_for(entry.get('title', ''), parse.get('output_path')),
                         json.dumps(entry, ensure_ascii=False), now))
                    count += 1
                self._db.execute('COMMIT')
            except Exception:
                self._db.execute('ROLLBACK')
                raise
        return count

    def source_for_doc(self, doc_id: str, pdf_name: str = '') -> Optional[Dict[str, Any]]:
        """The manifest entry of a paper, by doc_id, else by PDF file name."""
        with self._lock:
            row = self._db.execute('SELECT data FROM sources WHERE doc_id = ? ORDER BY seq LIMIT 1',
                                   (doc_id,)).fetchone()
            if row is None and pdf_name:
                for candidate in self._db.execute('SELECT source, data FROM sources ORDER BY seq'):
                    if Path(candidate['source']).name.casefold() == pdf_name.casefold():
                        row = candidate
                        break
        return json.loads(row['data']) if row else None

    # -- papers ----------------------------------------------------------

    def trashed_ids(self) -> Set[str]:
        with self._lock:
            return {row['doc_id'] for row in self._db.execute("SELECT doc_id FROM papers WHERE status = 'trashed'")}

    def paper_status(self, doc_id: str) -> str:
        with self._lock:
            row = self._db.execute('SELECT status FROM papers WHERE doc_id = ?', (doc_id,)).fetchone()
        return row['status'] if row else 'active'

    def paper_trashed_at(self, doc_id: str) -> Optional[str]:
        with self._lock:
            row = self._db.execute('SELECT trashed_at FROM papers WHERE doc_id = ?', (doc_id,)).fetchone()
        return row['trashed_at'] if row else None

    def delete_paper(self, doc_id: str) -> None:
        with self._lock:
            self._db.execute('DELETE FROM papers WHERE doc_id = ?', (doc_id,))

    def delete_sources(self, sources: Iterable[str]) -> int:
        with self._lock:
            return sum(self._db.execute('DELETE FROM sources WHERE source = ?', (source,)).rowcount
                       for source in sources)

    def set_status(self, doc_id: str, status: str) -> None:
        now = utc_now()
        with self._lock:
            self._db.execute(
                'INSERT INTO papers(doc_id, status, trashed_at, added_at, updated_at) VALUES (?, ?, ?, ?, ?) '
                'ON CONFLICT(doc_id) DO UPDATE SET status = excluded.status, trashed_at = excluded.trashed_at, '
                'updated_at = excluded.updated_at',
                (doc_id, status, now if status == 'trashed' else None, now, now))

    # -- jobs ------------------------------------------------------------

    def save_job(self, job: Dict[str, Any]) -> None:
        with self._lock:
            self._db.execute(
                'INSERT INTO jobs(id, status, data, created_at, updated_at) VALUES (?, ?, ?, ?, ?) '
                'ON CONFLICT(id) DO UPDATE SET status = excluded.status, data = excluded.data, '
                'updated_at = excluded.updated_at',
                (job['id'], job['status'], json.dumps(job, ensure_ascii=False), job.get('created_at'),
                 job.get('updated_at')))

    def load_jobs(self, limit: int = 200) -> List[Dict[str, Any]]:
        """The most recent jobs, oldest first."""
        with self._lock:
            rows = self._db.execute('SELECT data FROM jobs ORDER BY created_at DESC LIMIT ?', (limit,)).fetchall()
        return [json.loads(row['data']) for row in reversed(rows)]

    def query_jobs(self, statuses: List[str], query: str = '', offset: int = 0,
                   limit: int = 50) -> Tuple[List[Dict[str, Any]], int]:
        """A page of jobs, newest first, with the total that match. ``query``
        matches the paper name, source and doc_id (case-insensitive)."""
        where = [f'status IN ({",".join("?" * len(statuses))})'] if statuses else []
        params: List[Any] = list(statuses)
        if query:
            where.append("lower(ifnull(json_extract(data, '$.name'), '') || ' ' || "
                         "ifnull(json_extract(data, '$.source'), '') || ' ' || "
                         "ifnull(json_extract(data, '$.doc_id'), '')) LIKE ? ESCAPE '!'")
            escaped = query.lower().replace('!', '!!').replace('%', '!%').replace('_', '!_')
            params.append(f'%{escaped}%')
        clause = f'WHERE {" AND ".join(where)}' if where else ''
        with self._lock:
            total = self._db.execute(f'SELECT COUNT(*) FROM jobs {clause}', params).fetchone()[0]
            rows = self._db.execute(f'SELECT data FROM jobs {clause} ORDER BY created_at DESC LIMIT ? OFFSET ?',
                                    [*params, limit, offset]).fetchall()
        jobs = []
        for row in rows:
            data = json.loads(row['data'])
            data.pop('log', None)
            jobs.append(data)
        return jobs, total

    def job_counts(self) -> Dict[str, int]:
        with self._lock:
            rows = self._db.execute('SELECT status, COUNT(*) AS n FROM jobs GROUP BY status').fetchall()
        return {row['status']: row['n'] for row in rows}

    def prune_jobs(self, keep: int = 200) -> None:
        with self._lock:
            self._db.execute('DELETE FROM jobs WHERE id NOT IN (SELECT id FROM jobs ORDER BY created_at DESC LIMIT ?)',
                             (keep,))

    # -- events ----------------------------------------------------------

    def log_event(self, kind: str, doc_id: Optional[str] = None, **detail: Any) -> None:
        with self._lock:
            self._db.execute('INSERT INTO events(at, kind, doc_id, detail) VALUES (?, ?, ?, ?)',
                             (utc_now(), kind, doc_id, json.dumps(detail, ensure_ascii=False)))


_catalogs: Dict[Path, Catalog] = {}
_catalogs_lock = threading.Lock()


def default_path() -> Path:
    return get_settings().data_dir / CATALOG_FILE


def get_catalog(path: Path | str | None = None) -> Catalog:
    """The catalog at ``path`` (default ``DATA_DIR/catalog.db``), opened once per process."""
    resolved = Path(path or default_path()).expanduser().resolve()
    with _catalogs_lock:
        if resolved not in _catalogs:
            _catalogs[resolved] = Catalog(resolved)
        return _catalogs[resolved]


def close_all() -> None:
    with _catalogs_lock:
        for catalog in _catalogs.values():
            catalog.close()
        _catalogs.clear()

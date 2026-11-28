"""Keyword (BM25) index of the chunk collections, in SQLite FTS5.

Lives next to the Chroma store (``vector_db/keyword_index.sqlite3``) and
mirrors each chunk collection: record id, text, metadata and the tokenized
text that FTS5 ranks with BM25. Unlike the former in-memory rank_bm25 index
(rebuilt from the whole corpus after any change and pickled), it is updated
per paper when chunks are stored, queried from disk, and safe to share
between the web server and ingestion processes.

The index is derived data: ``sync`` reconciles it with Chroma (only the
missing or extra ids are touched), and ``--rebuild`` recreates it.

    uv run python -m scripts.keyword_index --sync            # reconcile with Chroma
    uv run python -m scripts.keyword_index --rebuild         # drop and refill
"""

from __future__ import annotations

import argparse
import json
import re
import threading
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from kb.catalog import connect, migrate

INDEX_FILE = 'keyword_index.sqlite3'

_STOPWORDS = frozenset(
    'a an and are as at be by for from has have how in into is it its of on or that the their this to was were what '
    'which with paper section we our these those can does do using use used based between than then also'.split()
)
_TOKEN = re.compile(r'[a-z0-9]+(?:[-_.][a-z0-9]+)*')


def tokenize(text: str) -> List[str]:
    """Lower-cased terms; technical names keep their inner -_. ("gpt-4o", "0.45")."""
    return [t for t in _TOKEN.findall((text or '').lower()) if t not in _STOPWORDS and len(t) > 1]


# Text is stored pre-tokenized (space-separated terms), so FTS5 only has to
# split on spaces: "-", "_" and "." are token characters.
MIGRATIONS: List[List[str]] = [
    [
        """CREATE TABLE chunks (
    id         INTEGER PRIMARY KEY,
    collection TEXT NOT NULL,
    record_id  TEXT NOT NULL,
    doc_id     TEXT NOT NULL,
    type       TEXT,
    document   TEXT,
    meta       TEXT,
    body       TEXT,
    UNIQUE(collection, record_id)
)""",
        """CREATE INDEX chunks_doc ON chunks(collection, doc_id)""",
        """CREATE VIRTUAL TABLE chunks_fts USING fts5(
    body, content='chunks', content_rowid='id', tokenize="unicode61 remove_diacritics 0 tokenchars '-_.'"
)""",
        """CREATE TRIGGER chunks_ai AFTER INSERT ON chunks BEGIN
    INSERT INTO chunks_fts(rowid, body) VALUES (new.id, new.body);
END""",
        """CREATE TRIGGER chunks_ad AFTER DELETE ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, body) VALUES ('delete', old.id, old.body);
END""",
        """CREATE TABLE papers (
    collection TEXT NOT NULL,
    doc_id     TEXT NOT NULL,
    meta       TEXT,
    PRIMARY KEY (collection, doc_id)
)""",
    ],
]


def _doc_id(meta: Dict[str, Any]) -> str:
    return meta.get('doc_id') or meta.get('document') or ''


class KeywordIndex:
    def __init__(self, path: Path | str):
        self.path = Path(path)
        self._lock = threading.RLock()
        self._db = connect(self.path)
        migrate(self._db, MIGRATIONS)

    def close(self) -> None:
        with self._lock:
            self._db.close()

    # -- writing ---------------------------------------------------------

    def _transaction(self):
        index = self

        class _Tx:
            def __enter__(self):
                index._lock.acquire()
                index._db.execute('BEGIN IMMEDIATE')
                return index._db

            def __exit__(self, exc_type, *_):
                try:
                    index._db.execute('ROLLBACK' if exc_type else 'COMMIT')
                finally:
                    index._lock.release()
                return False

        return _Tx()

    @staticmethod
    def _insert(db, collection: str, rows: Iterable[Tuple[str, str, Dict[str, Any]]]) -> Set[str]:
        docs: Dict[str, Dict[str, Any]] = {}
        for record_id, document, meta in rows:
            meta = meta or {}
            doc_id = _doc_id(meta)
            # Delete + insert (not INSERT OR REPLACE: its implicit delete skips the FTS trigger).
            db.execute('DELETE FROM chunks WHERE collection = ? AND record_id = ?', (collection, record_id))
            db.execute(
                'INSERT INTO chunks(collection, record_id, doc_id, type, document, meta, body) '
                'VALUES (?, ?, ?, ?, ?, ?, ?)',
                (collection, record_id, doc_id, meta.get('type', 'chunk'), document or '',
                 json.dumps(meta, ensure_ascii=False), ' '.join(tokenize(document or ''))))
            docs.setdefault(doc_id, meta)
        for doc_id, meta in docs.items():
            db.execute('INSERT OR REPLACE INTO papers(collection, doc_id, meta) VALUES (?, ?, ?)',
                       (collection, doc_id, json.dumps(meta, ensure_ascii=False)))
        return set(docs)

    @staticmethod
    def _drop_orphan_papers(db, collection: str) -> None:
        db.execute('DELETE FROM papers WHERE collection = ? AND doc_id NOT IN '
                   '(SELECT DISTINCT doc_id FROM chunks WHERE collection = ?)', (collection, collection))

    def replace_documents(self, collection: str, ids: Sequence[str], documents: Sequence[str],
                          metas: Sequence[Dict[str, Any]]) -> None:
        """All chunks of the papers in ``metas`` become exactly these records
        (mirrors ``store_in_chroma``, which replaces a paper's chunks)."""
        doc_ids = {_doc_id(meta or {}) for meta in metas}
        with self._transaction() as db:
            for doc_id in doc_ids:
                db.execute('DELETE FROM chunks WHERE collection = ? AND doc_id = ?', (collection, doc_id))
            self._insert(db, collection, zip(ids, documents, metas))
            self._drop_orphan_papers(db, collection)

    def remove_documents(self, collection: str, doc_ids: Iterable[str]) -> None:
        with self._transaction() as db:
            for doc_id in doc_ids:
                db.execute('DELETE FROM chunks WHERE collection = ? AND doc_id = ?', (collection, doc_id))
            self._drop_orphan_papers(db, collection)

    def drop_collection(self, collection: str) -> None:
        with self._transaction() as db:
            db.execute('DELETE FROM chunks WHERE collection = ?', (collection,))
            db.execute('DELETE FROM papers WHERE collection = ?', (collection,))

    def sync(self, collection: str, chroma_collection, batch: int = 2000) -> Tuple[int, int]:
        """Make the index hold exactly the ids of ``chroma_collection``:
        fetch only the missing records, delete the extra ones. Returns
        (added, removed)."""
        chroma_ids = set(chroma_collection.get(include=[])['ids'])
        with self._lock:
            indexed = {row[0] for row in self._db.execute(
                'SELECT record_id FROM chunks WHERE collection = ?', (collection,))}
        missing = sorted(chroma_ids - indexed)
        extra = indexed - chroma_ids
        if not missing and not extra:
            return 0, 0
        with self._transaction() as db:
            for record_id in extra:
                db.execute('DELETE FROM chunks WHERE collection = ? AND record_id = ?', (collection, record_id))
            for start in range(0, len(missing), batch):
                got = chroma_collection.get(ids=missing[start:start + batch], include=['documents', 'metadatas'])
                self._insert(db, collection, zip(got['ids'], got['documents'], got['metadatas']))
            self._drop_orphan_papers(db, collection)
        return len(missing), len(extra)

    # -- reading ---------------------------------------------------------

    def count(self, collection: str) -> int:
        with self._lock:
            return self._db.execute('SELECT COUNT(*) FROM chunks WHERE collection = ?', (collection,)).fetchone()[0]

    def search(self, collection: str, query: str, limit: Optional[int] = None,
               doc_ids: Optional[Sequence[str]] = None, exclude_doc_ids: Optional[Iterable[str]] = None
               ) -> Iterable[Tuple[str, str, Dict[str, Any], float]]:
        """(record_id, document, meta, score) by BM25, best first. Any query
        term may match (OR), like the former rank_bm25 scoring."""
        terms = list(dict.fromkeys(tokenize(query)))
        if not terms:
            return []
        sql = ['SELECT c.record_id, c.document, c.meta, -bm25(chunks_fts) AS score FROM chunks_fts '
               'JOIN chunks c ON c.id = chunks_fts.rowid WHERE chunks_fts MATCH ? AND c.collection = ?']
        params: List[Any] = [' OR '.join(f'"{t}"' for t in terms), collection]
        if doc_ids is not None:
            sql.append(f"AND c.doc_id IN ({','.join('?' * len(doc_ids))})")
            params += list(doc_ids)
        exclude = list(exclude_doc_ids or ())
        if exclude:
            sql.append(f"AND c.doc_id NOT IN ({','.join('?' * len(exclude))})")
            params += exclude
        sql.append('ORDER BY score DESC')
        if limit is not None:
            sql.append('LIMIT ?')
            params.append(limit)
        with self._lock:
            rows = self._db.execute(' '.join(sql), params).fetchall()
        return [(r['record_id'], r['document'], json.loads(r['meta'] or '{}'), r['score']) for r in rows]

    def records(self, collection: str, doc_ids: Sequence[str], type: Optional[str] = None
                ) -> List[Tuple[str, str, Dict[str, Any]]]:
        sql = f"SELECT record_id, document, meta FROM chunks WHERE collection = ? AND doc_id IN ({','.join('?' * len(doc_ids))})"
        params: List[Any] = [collection, *doc_ids]
        if type:
            sql += ' AND type = ?'
            params.append(type)
        with self._lock:
            rows = self._db.execute(sql + ' ORDER BY id', params).fetchall()
        return [(r['record_id'], r['document'], json.loads(r['meta'] or '{}')) for r in rows]

    def papers(self, collection: str) -> Dict[str, Dict[str, Any]]:
        """doc_id -> paper-level metadata (title, year, authors, paths)."""
        with self._lock:
            rows = self._db.execute('SELECT doc_id, meta FROM papers WHERE collection = ?', (collection,)).fetchall()
        return {r['doc_id']: json.loads(r['meta'] or '{}') for r in rows}

    def paper_meta(self, collection: str, doc_id: str) -> Dict[str, Any]:
        with self._lock:
            row = self._db.execute('SELECT meta FROM papers WHERE collection = ? AND doc_id = ?',
                                   (collection, doc_id)).fetchone()
        return json.loads(row['meta']) if row and row['meta'] else {}


_indexes: Dict[Path, KeywordIndex] = {}
_indexes_lock = threading.Lock()


def index_path(chroma_dir: str | Path | None = None) -> Path:
    from .vectorstore import DEFAULT_CHROMA_DIR, resolve_chroma_dir

    return resolve_chroma_dir(chroma_dir or DEFAULT_CHROMA_DIR).parent / INDEX_FILE


def get_index(chroma_dir: str | Path | None = None) -> KeywordIndex:
    """The keyword index that belongs to a Chroma directory, opened once per process."""
    path = index_path(chroma_dir).resolve()
    with _indexes_lock:
        if path not in _indexes:
            _indexes[path] = KeywordIndex(path)
        return _indexes[path]


def close_all() -> None:
    """Close every open index (before its file is moved, e.g. by a restore)."""
    with _indexes_lock:
        for index in _indexes.values():
            index.close()
        _indexes.clear()


def main() -> None:
    from .vectorstore import DEFAULT_CHROMA_DIR, DEFAULT_COLLECTION, get_client

    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--collection', action='append', help=f'Chunk collection (default {DEFAULT_COLLECTION})')
    parser.add_argument('--chroma-dir', default=DEFAULT_CHROMA_DIR)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--sync', action='store_true', help='Reconcile with Chroma (default)')
    mode.add_argument('--rebuild', action='store_true', help='Drop the collection from the index and refill it')
    args = parser.parse_args()
    index = get_index(args.chroma_dir)
    for name in args.collection or [DEFAULT_COLLECTION]:
        collection = get_client(args.chroma_dir).get_collection(name)
        if args.rebuild:
            index.drop_collection(name)
        added, removed = index.sync(name, collection)
        print(f'{name}: {index.count(name)} records indexed (+{added} / -{removed}) -> {index.path}')


if __name__ == '__main__':
    main()

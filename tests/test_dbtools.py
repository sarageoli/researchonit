"""kb db: check / fix, backup / restore, export, import from another checkout,
collection admin, and holding the scheduler for a backup."""

import json
import threading
import time

import shutil

import pytest
from test_library import lib  # noqa: F401  (the two-paper temporary library)

from kb import dbtools


@pytest.fixture
def db(lib, monkeypatch):  # noqa: F811
    monkeypatch.setattr(dbtools, 'OUTPUT_DIR', lib['out'])
    monkeypatch.setattr(dbtools, 'PDF_DIR', lib['tmp'] / 'bib' / 'articles')
    monkeypatch.setattr(dbtools, 'ROOT_DIR', lib['tmp'])
    return lib


def kinds(issues):
    return sorted(i.kind for i in issues)


def test_check_finds_and_fixes_safe_problems(db):
    from scripts.keyword_index import get_index
    from scripts.manifest_manager import ManifestManager

    assert dbtools.check() == []
    db['chunks'].upsert(ids=['Z::1'], embeddings=[[0.5, 0.5]], documents=['zombie'],
                        metadatas=[{'doc_id': 'Z', 'document': 'Z'}])           # no files: orphan
    get_index(db['chroma']).remove_documents('chunks', ['B'])                    # keyword index out of step
    manager = ManifestManager()
    manager.add_entry(str(db['tmp'] / 'C.pdf'), 'file', 'C').mark_parse_completed(
        str(db['out'] / 'folder' / 'C' / 'processed' / 'document.json'), 'h')  # output missing
    manager.save()

    found = dbtools.check()
    assert kinds(found) == ['keyword_index_mismatch', 'missing_pdf', 'orphan_records', 'stale_stage']
    orphan = next(i for i in found if i.kind == 'orphan_records')
    assert orphan.doc_ids == ['Z'] and orphan.fixable and not orphan.fixed

    fixed = dbtools.check(fix=True)
    assert all(i.fixed for i in fixed if i.fixable)
    assert db['chunks'].get(where={'doc_id': 'Z'})['ids'] == []
    assert get_index(db['chroma']).count('chunks') == db['chunks'].count()
    assert not ManifestManager().get_entry(str(db['tmp'] / 'C.pdf')).is_parse_completed()
    assert kinds(dbtools.check()) == ['missing_pdf']  # only reported: the PDF is gone


def test_check_reports_duplicate_pdfs(db):
    for doc_id, content_hash in (('A', 'same'), ('B', 'same')):
        path = db['papers'][doc_id]['document']
        path.write_text(json.dumps({'doc_id': doc_id, 'content_hash': content_hash}), encoding='utf-8')
    db['chunks'].delete(where={'doc_id': 'B'})
    from scripts.keyword_index import get_index
    get_index(db['chroma']).remove_documents('chunks', ['B'])
    (issue,) = dbtools.check()
    assert issue.kind == 'duplicate_paper' and issue.doc_ids == ['B', 'A']


def test_backup_contents_and_restore_refuses_while_stores_are_open(db):
    import os
    import zipfile

    from kb.catalog import get_catalog

    archive = dbtools.backup()
    assert archive.is_file() and archive.parent == dbtools.backup_dir()
    names = zipfile.ZipFile(archive).namelist()
    assert 'data/catalog.db' in names and 'vector_db/keyword_index.sqlite3' in names
    assert any(n.startswith('vector_db/chroma/') for n in names)
    with pytest.raises(ValueError):
        dbtools.restore(db['tmp'] / 'meta.json')
    if os.name == 'nt':  # this process still has Chroma's files open: nothing may change
        with pytest.raises(RuntimeError, match='Stop the web server'):
            dbtools.restore(archive)
        assert db['chroma'].is_dir() and get_catalog().paper_status('A') == 'active'
        assert sorted(db['chunks'].get()['ids']) == ['A::1', 'A::2', 'B::1']


def test_restore_replaces_the_stores_and_keeps_the_old_ones(tmp_path, monkeypatch):
    import sqlite3
    import zipfile

    from scripts import vectorstore

    chroma = tmp_path / 'vector_db' / 'chroma'
    chroma.mkdir(parents=True)
    (chroma / 'old.bin').write_bytes(b'old')
    monkeypatch.setattr(vectorstore, 'DEFAULT_CHROMA_DIR', str(chroma))
    catalog_file = tmp_path / 'backup-catalog.db'
    sqlite3.connect(str(catalog_file)).close()
    archive = tmp_path / 'kb-backup-test.zip'
    with zipfile.ZipFile(archive, 'w') as zf:
        zf.writestr('backup.json', '{}')
        zf.write(catalog_file, 'data/catalog.db')
        zf.writestr('vector_db/chroma/new.bin', b'new')
    aside = dbtools.restore(archive)
    assert (chroma / 'new.bin').read_bytes() == b'new' and not (chroma / 'old.bin').exists()
    assert (aside / 'vector_db__chroma' / 'old.bin').read_bytes() == b'old'


def test_export_formats(db):
    rows = dbtools.paper_records()
    assert [r['doc_id'] for r in rows] == ['A', 'B']
    assert json.loads(dbtools.export(rows, 'json'))[0]['doc_id'] == 'A'
    assert dbtools.export(rows, 'csv').splitlines()[0].startswith('doc_id,title,authors')
    bib = dbtools.export([{**rows[0], 'authors': ['Ada Lovelace'], 'year': 2025, 'title': 'Agentic memories'}], 'bibtex')
    assert bib.startswith('@article{lovelace2025agentic,') and 'author = {Ada Lovelace}' in bib
    with pytest.raises(ValueError):
        dbtools.export(rows, 'xml')


def test_import_from_another_checkout(db, tmp_path):
    import chromadb

    from scripts.keyword_index import get_index
    from scripts.manifest_manager import ManifestManager

    other = tmp_path / 'other'
    (other / 'output' / 'folder' / 'Q' / 'processed').mkdir(parents=True)
    (other / 'output' / 'folder' / 'Q' / 'processed' / 'document.json').write_text('{"doc_id": "Q"}', encoding='utf-8')
    (other / 'bib' / 'articles').mkdir(parents=True)
    (other / 'bib' / 'articles' / 'Q.pdf').write_bytes(b'%PDF q')
    pdf_q = str(other / 'bib' / 'articles' / 'Q.pdf')
    (other / 'static' / 'json').mkdir(parents=True)
    (other / 'static' / 'json' / 'manifest.json').write_text(json.dumps([
        {'source': pdf_q, 'source_type': 'file', 'title': 'Q'},
        {'source': str(other / 'bib' / 'articles' / 'A.pdf'), 'source_type': 'file', 'title': 'A'},  # already here
    ]), encoding='utf-8')
    client = chromadb.PersistentClient(path=str(other / 'vector_db' / 'chroma'))
    client.create_collection('chunks').upsert(ids=['Q::1', 'X::1'], embeddings=[[0.1, 0.9], [0.9, 0.1]],
                                              documents=['quantum', 'other'],
                                              metadatas=[{'doc_id': 'Q', 'pdf_path': pdf_q}, {'doc_id': 'X'}])
    del client

    assert dbtools.import_legacy(other, dry_run=True) == {
        'papers': 1, 'pdfs': 1, 'sources': 1, 'records': 1, 'conversations': 0}
    assert not (db['out'] / 'folder' / 'Q').exists()  # dry run changed nothing

    report = dbtools.import_legacy(other, log=lambda message: None)
    assert report['papers'] == 1 and report['records'] == 1
    assert (db['out'] / 'folder' / 'Q' / 'processed' / 'document.json').is_file()
    assert not dbtools.foreign_paths()  # copied documents point at this checkout
    record = db['chunks'].get(ids=['Q::1'], include=['metadatas'])['metadatas'][0]
    assert record['pdf_path'] == str(db['tmp'] / 'bib' / 'articles' / 'Q.pdf')  # re-pathed to this checkout
    assert [r[0] for r in get_index(db['chroma']).search('chunks', 'quantum')] == ['Q::1']
    assert sorted(e.title for e in ManifestManager().entries) == ['A', 'B', 'Q']  # A not duplicated
    assert dbtools.import_legacy(other, log=lambda message: None)['papers'] == 0  # nothing new the second time
    db['chunks'].upsert(ids=['Q::stale'], embeddings=[[0.5, 0.5]], documents=['old'], metadatas=[{'doc_id': 'Q'}])
    assert dbtools.import_legacy(other, update=True, papers=['B'], log=lambda message: None)['papers'] == 0
    assert dbtools.import_legacy(other, update=True, papers=['Q'], log=lambda message: None)['papers'] == 1
    assert db['chunks'].get(ids=['Q::stale'])['ids'] == []  # the older copy's records are replaced
    dbtools.get_catalog().set_status('Q', 'trashed')
    shutil.rmtree(db['out'] / 'folder' / 'Q')
    (db['tmp'] / 'bib' / 'articles' / 'Q.pdf').unlink()
    assert dbtools.import_legacy(other, log=lambda message: None) == {
        'papers': 0, 'pdfs': 0, 'sources': 0, 'records': 0, 'conversations': 0}  # removed papers stay removed
    with pytest.raises(ValueError):
        dbtools.import_legacy(db['tmp'] / 'nowhere')


def test_drop_and_rename_collections(db, monkeypatch):
    from scripts import vectorstore
    from scripts.keyword_index import get_index

    with pytest.raises(ValueError, match='active collection'):
        dbtools.drop_collection('chunks')
    dbtools.rename_collection('chunks', 'chunks_old')
    assert get_index(db['chroma']).count('chunks_old') == 3
    assert dbtools.drop_collection('chunks_old') == 3
    assert 'chunks_old' not in [c.name for c in vectorstore.get_client(str(db['chroma'])).list_collections()]


def test_hold_waits_for_running_stages_and_blocks_new_ones():
    from kb.resources import ResourceManager, Resources

    spec = Resources(cpus=4, ram_total_gb=8, ram_available_gb=4, gpu_gb=None, download=1, parse=1, remote_llm=1,
                     local_llm=1, gpu=1, max_active_jobs=2, min_free_mb=0)
    manager = ResourceManager(spec, free_memory_mb=lambda: 10_000)
    release = threading.Event()

    def running():
        with manager.acquire(['parse']):
            release.wait(5)

    worker = threading.Thread(target=running)
    worker.start()
    time.sleep(0.1)
    manager.hold('paused for a backup')
    assert not manager.wait_idle(0.2)  # the running stage still holds its slot
    reasons = []
    starter = threading.Thread(target=lambda: manager.acquire(['write'], on_wait=reasons.append).__enter__())
    starter.start()
    release.set()
    worker.join()
    assert manager.wait_idle(2)
    time.sleep(0.2)
    assert reasons and reasons[-1] == 'paused for a backup'  # nothing new starts while held
    manager.release()
    starter.join(2)
    assert not starter.is_alive()


def test_export_endpoint(db, monkeypatch):
    from fastapi.testclient import TestClient

    from kb.api.app import create_app

    client = TestClient(create_app())
    response = client.get('/api/papers/export?format=csv&doc_ids=B')
    assert response.status_code == 200 and 'attachment; filename=papers.csv' in response.headers['content-disposition']
    lines = response.content.decode('utf-8-sig').splitlines()
    assert lines[0].startswith('doc_id,') and lines[1].startswith('B,')
    assert client.get('/api/papers/export?format=xml').status_code == 400


def test_paths_of_another_copy_map_to_this_checkout(tmp_path, monkeypatch):
    from kb import paths

    here_root, other = tmp_path / 'v2', tmp_path / 'old'
    (here_root / 'bib' / 'articles').mkdir(parents=True)
    (here_root / 'bib' / 'articles' / 'a.pdf').write_bytes(b'%PDF')
    monkeypatch.setattr(paths, 'ROOT_DIR', here_root)
    assert paths.here(str(other / 'bib' / 'articles' / 'a.pdf')) == str(here_root / 'bib' / 'articles' / 'a.pdf')
    assert paths.here(str(other / 'bib' / 'articles' / 'missing.pdf')) == str(other / 'bib' / 'articles' / 'missing.pdf')
    assert paths.here(r'C:\Zotero\storage\x.pdf') == r'C:\Zotero\storage\x.pdf'  # outside the project: unchanged
    assert paths.inside(here_root / 'bib') and not paths.inside(other / 'bib')


def test_load_document_never_follows_a_stored_article_dir(tmp_path):
    from scripts.embedding_stage import load_document

    other = tmp_path / 'other' / 'output' / 'folder' / 'P'
    (other / 'extracted').mkdir(parents=True)
    (other / 'extracted' / 'article.md').write_text('OTHER COPY', encoding='utf-8')
    mine = tmp_path / 'mine' / 'output' / 'folder' / 'P'
    (mine / 'extracted').mkdir(parents=True)
    (mine / 'processed').mkdir()
    (mine / 'extracted' / 'article.md').write_text('THIS COPY', encoding='utf-8')
    document = mine / 'processed' / 'document.json'
    document.write_text(json.dumps({'doc_id': 'P', 'chunks': [], 'paths': {'article_dir': str(other)}}),
                        encoding='utf-8')
    loaded = load_document(str(document))
    assert loaded['_article_dir'] == str(mine) and loaded['_article_md'] == 'THIS COPY'


def test_check_fix_repaths_and_merges_entries_of_another_copy(db, monkeypatch):
    from kb import paths
    from scripts.manifest_manager import ManifestManager

    monkeypatch.setattr(paths, 'ROOT_DIR', db['tmp'])
    old = db['tmp'].parent / 'old-copy'
    manager = ManifestManager()
    entry = manager.add_entry(str(old / 'bib' / 'articles' / 'A.pdf'), 'file', 'A')  # recorded by the other copy
    entry.mark_parse_completed(str(old / 'output' / 'folder' / 'A' / 'processed' / 'document.json'), 'h')
    entry.mark_embed_completed('h', 2, 'chunks')
    manager.save()
    assert len(ManifestManager().entries) == 3  # A twice: once with this copy's path (from the fixture)
    found = {i.kind for i in dbtools.foreign_paths()}
    assert 'foreign_paths_catalog' in found
    fixed = dbtools.foreign_paths(fix=True)
    assert all(i.fixed for i in fixed)
    entries = ManifestManager().entries
    assert sorted(e.title for e in entries) == ['A', 'B']
    kept = next(e for e in entries if e.title == 'A')
    assert kept.is_embed_completed() and str(db['tmp']) in kept.data['source']  # the processed one, re-pathed
    assert dbtools.foreign_paths() == []

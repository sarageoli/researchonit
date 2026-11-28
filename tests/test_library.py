"""Removing papers: plan, trash, restore, purge, and the API, on a temporary
library of two papers (Chroma, keyword index, catalog, files, inventory)."""

import json
from pathlib import Path

import pytest

from kb import library
from kb.catalog import get_catalog

PDF_A = b'%PDF-1.7\npaper A\n%%EOF'


def _write(path: Path, data) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding='utf-8')
    return path


@pytest.fixture
def lib(tmp_path, monkeypatch):
    from scripts import doc_structure, facets, keyword_index, vectorstore
    from scripts.manifest_manager import ManifestManager

    out, bib, chroma = tmp_path / 'output', tmp_path / 'bib' / 'articles', tmp_path / 'vector_db' / 'chroma'
    monkeypatch.setattr(library, 'OUTPUT_DIR', out)
    monkeypatch.setattr(library, 'LIBRARY_PDF_DIR', bib)
    monkeypatch.setattr(library, 'ROOT_DIR', tmp_path)
    monkeypatch.setattr(vectorstore, 'DEFAULT_CHROMA_DIR', str(chroma))
    monkeypatch.setattr(vectorstore, 'DEFAULT_COLLECTION', 'chunks')
    original_paths = facets.document_paths
    monkeypatch.setattr(facets, 'document_paths', lambda output_dir=out: original_paths(out))
    monkeypatch.setattr(doc_structure, 'METADATA_OVERRIDES_PATH', _write(tmp_path / 'meta.json', {'A': {'year': 2025}}))
    after = []
    monkeypatch.setattr(library, '_after_change', lambda changed=None, pruned=False: after.append(changed))

    papers = {}
    for doc_id, pdf in (('A', bib / 'A.pdf'), ('B', tmp_path / 'zotero' / 'B.pdf')):
        pdf.parent.mkdir(parents=True, exist_ok=True)
        pdf.write_bytes(PDF_A if doc_id == 'A' else b'%PDF-1.7\nB\n%%EOF')
        document = _write(out / 'folder' / doc_id / 'processed' / 'document.json', {'doc_id': doc_id})
        papers[doc_id] = {'pdf': pdf, 'document': document}
    _write(out / 'folder' / 'A' / 'processed' / 'facets.json', {
        'doc_id': 'A', 'facets': {'benchmarks': [{'name': 'AlphaBench', 'verified': True, 'role': 'introduced'}]}})
    _write(out / 'folder' / 'B' / 'processed' / 'facets.json', {
        'doc_id': 'B', 'facets': {'benchmarks': [{'name': 'BetaBench', 'verified': True, 'role': 'evaluation'}]},
        'mentions': {'benchmarks': [{'name': 'AlphaBench', 'role': 'mentioned'}, {'name': 'Gamma', 'role': 'mentioned'}]}})

    def meta(doc_id):
        return {'doc_id': doc_id, 'document': doc_id, 'paper_title': f'Paper {doc_id}', 'type': 'chunk',
                'pdf_path': str(papers[doc_id]['pdf']), 'article_path': str(papers[doc_id]['document'])}

    chunks = vectorstore.get_collection('chunks', str(chroma))
    chunks.upsert(ids=['A::1', 'A::2', 'B::1'], embeddings=[[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]],
                  documents=['alpha one', 'alpha two', 'beta'], metadatas=[meta('A'), meta('A'), meta('B')])
    vectorstore.get_collection('summaries', str(chroma)).upsert(
        ids=['A::summary::brief'], embeddings=[[1.0, 0.0]], documents=['summary'], metadatas=[meta('A')])
    keyword_index.get_index(chroma).replace_documents('chunks', ['A::1', 'A::2', 'B::1'],
                                                      ['alpha one', 'alpha two', 'beta'], [meta('A'), meta('A'), meta('B')])
    manager = ManifestManager()
    for doc_id in papers:
        manager.add_entry(str(papers[doc_id]['pdf']), 'file', doc_id).mark_parse_completed(
            str(papers[doc_id]['document']), 'h')
    manager.save()
    yield {'papers': papers, 'chunks': chunks, 'chroma': chroma, 'out': out, 'after': after, 'tmp': tmp_path}
    vectorstore.reset_client(str(chroma))


def test_removal_plan_lists_everything(lib):
    plan = library.removal_plan('A')
    assert plan.records == {'chunks': 2, 'summaries': 1} and plan.keyword_records == 2
    assert plan.pdf_moved and plan.pdf_path == str(lib['papers']['A']['pdf'])
    assert plan.mention_names == ['AlphaBench'] and plan.metadata_override
    assert len(plan.manifest_sources) == 1 and plan.status == 'active'
    assert not library.removal_plan('B').pdf_moved  # outside bib/articles: never moved
    with pytest.raises(library.LibraryError, match='Unknown paper'):
        library.removal_plan('nope')


def test_trash_hides_moves_and_restore_brings_back(lib):
    from scripts.facets import load_facets
    from scripts.retrieval import Retriever

    plan = library.trash('A')
    trash = Path(plan.trash_path)
    assert get_catalog().paper_status('A') == 'trashed'
    assert not (lib['out'] / 'folder' / 'A').exists() and (trash / 'article' / 'processed' / 'document.json').is_file()
    assert not lib['papers']['A']['pdf'].exists() and (trash / 'A.pdf').is_file()
    mentions = load_facets(lib['papers']['B']['document'])['mentions']['benchmarks']
    assert [m['name'] for m in mentions] == ['Gamma']  # AlphaBench came only from A
    retriever = Retriever(collection='chunks', chroma_dir=str(lib['chroma']))
    retriever._index_ready = True
    assert [p['doc_id'] for p in retriever.list_papers()] == ['B']
    assert {s.doc_id for s in retriever._sparse('alpha beta', 5, None)} == {'B'}
    assert [t['doc_id'] for t in library.list_trash()] == ['A']
    with pytest.raises(library.LibraryError, match='already in the trash'):
        library.trash('A')

    library.restore('A')
    assert get_catalog().paper_status('A') == 'active' and not trash.exists()
    assert lib['papers']['A']['pdf'].read_bytes() == PDF_A and lib['papers']['A']['document'].is_file()
    assert lib['after'][-1] == [lib['papers']['A']['document']]  # mentions rescanned for A
    assert [p['doc_id'] for p in retriever.list_papers()] == ['A', 'B']


def test_purge_deletes_everything_of_one_paper_only(lib):
    from scripts import doc_structure
    from scripts.keyword_index import get_index
    from scripts.manifest_manager import ManifestManager

    with pytest.raises(library.LibraryError, match='must be in the trash'):
        library.purge('A')
    trash = Path(library.trash('A').trash_path)
    library.purge('A')
    assert lib['chunks'].get(where={'doc_id': 'A'})['ids'] == []
    assert lib['chunks'].get()['ids'] == ['B::1']
    assert library._records('A') == {}
    assert get_index(lib['chroma']).records('chunks', ['A']) == []
    assert get_index(lib['chroma']).records('chunks', ['B']) != []
    assert [e.title for e in ManifestManager().entries] == ['B']
    assert 'A' not in json.loads(Path(doc_structure.METADATA_OVERRIDES_PATH).read_text())
    assert not trash.exists() and get_catalog().paper_status('A') == 'active'  # row gone
    events = [row['kind'] for row in get_catalog()._db.execute('SELECT kind FROM events')]
    assert events == ['trashed', 'purged']


def test_purge_older_than(lib):
    library.trash('A')
    assert library.purge_older_than(1) == []      # trashed just now
    assert library.purge_older_than(0) == ['A']


def test_re_adding_a_trashed_pdf_restores_it(lib):
    from kb.scheduler import Job
    from kb.stages import StageContext, _restore_if_trashed
    from scripts.ingest_jobs import IngestOptions

    library.trash('A')
    again = lib['tmp'] / 'bib' / 'articles' / 'A_2.pdf'
    again.write_bytes(PDF_A)
    job = Job('j1', 'upload', 'A copy.pdf', IngestOptions())
    job.set_pdf(again, False)
    logs = []
    _restore_if_trashed(job, StageContext(log=logs.append))
    assert get_catalog().paper_status('A') == 'active' and job.doc_id == 'A'
    assert job.pdf_path == str(lib['papers']['A']['pdf']) and not again.exists() and job.duplicate
    assert 'restored' in logs[0]


def test_api_trash_restore_and_purge(lib, monkeypatch):
    from fastapi.testclient import TestClient

    from kb.api import services
    from kb.api.app import create_app
    from kb.scheduler import Scheduler

    monkeypatch.setattr(services, 'scheduler', Scheduler(stages={}, persist=False))
    client = TestClient(create_app())
    plan = client.get('/api/papers/A/removal-plan').json()['plan']
    assert plan['records'] == {'chunks': 2, 'summaries': 1}
    assert client.get('/api/papers/nope/removal-plan').status_code == 404

    assert client.delete('/api/papers/A').json()['paper']['status'] == 'trashed'
    assert client.delete('/api/papers/A').status_code == 409
    gone = client.get('/api/papers/A/article')
    assert gone.status_code == 410 and gone.json()['removed'] is True
    assert [p['doc_id'] for p in client.get('/api/trash').json()['papers']] == ['A']
    assert client.post('/api/papers/A/restore').status_code == 200
    assert client.get('/api/trash').json()['papers'] == []

    batch = client.post('/api/papers/batch-delete', json={'doc_ids': ['A', 'nope'], 'purge': True}).json()
    assert batch['status'] == 'partial' and [p['doc_id'] for p in batch['papers']] == ['A']
    assert batch['papers'][0]['status'] == 'deleted' and 'nope' in batch['errors']
    assert lib['chunks'].get(where={'doc_id': 'A'})['ids'] == []

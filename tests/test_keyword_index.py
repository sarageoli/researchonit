"""SQLite FTS5 keyword index, its sync with Chroma, the trash filter and the library endpoint."""

from scripts.keyword_index import KeywordIndex, tokenize
from scripts.retrieval import Retriever


def meta(doc_id, title=None, kind='chunk', **extra):
    return {'doc_id': doc_id, 'paper_title': title or doc_id.upper(), 'type': kind, 'year': 2025, **extra}


class FakeChroma:
    """The two Collection.get shapes the index uses."""

    def __init__(self, records):
        self.records = records  # id -> (document, meta)

    def get(self, ids=None, include=()):
        ids = list(self.records) if ids is None else ids
        return {'ids': ids, 'documents': [self.records[i][0] for i in ids],
                'metadatas': [self.records[i][1] for i in ids]}


def test_search_ranks_by_bm25_and_keeps_technical_terms(tmp_path):
    index = KeywordIndex(tmp_path / 'k.sqlite3')
    index.replace_documents('c', ['A::1', 'B::1', 'C::1'], [
        'AgentDojo measures prompt injection on GPT-4o agents. AgentDojo again.',
        'We evaluate on AgentDojo once.',
        'Unrelated text about memory.'], [meta('A'), meta('B'), meta('C')])
    hits = index.search('c', 'AgentDojo results for gpt-4o', limit=5)
    assert [h[0] for h in hits] == ['A::1', 'B::1']
    assert hits[0][3] > hits[1][3] > 0
    assert index.search('c', 'gpt-4o', doc_ids=['B']) == []
    assert [h[0] for h in index.search('c', 'agentdojo', exclude_doc_ids=['A'])] == ['B::1']
    assert tokenize('the GPT-4o and F1=0.45') == ['gpt-4o', 'f1', '0.45']


def test_replace_documents_replaces_a_papers_chunks_and_papers(tmp_path):
    index = KeywordIndex(tmp_path / 'k.sqlite3')
    index.replace_documents('c', ['A::1', 'A::2'], ['alpha one', 'alpha two'], [meta('A'), meta('A')])
    index.replace_documents('c', ['A::1'], ['beta'], [meta('A', title='New title')])
    assert index.count('c') == 1
    assert index.search('c', 'alpha') == [] and [h[0] for h in index.search('c', 'beta')] == ['A::1']
    assert index.paper_meta('c', 'A')['paper_title'] == 'New title'
    index.remove_documents('c', ['A'])
    assert index.count('c') == 0 and index.papers('c') == {}


def test_sync_only_touches_missing_and_extra_ids(tmp_path):
    index = KeywordIndex(tmp_path / 'k.sqlite3')
    index.replace_documents('c', ['A::1', 'Z::1'], ['alpha', 'zombie'], [meta('A'), meta('Z')])
    chroma = FakeChroma({'A::1': ('alpha', meta('A')), 'B::1': ('bravo', meta('B'))})
    assert index.sync('c', chroma) == (1, 1)
    assert set(index.papers('c')) == {'A', 'B'}
    assert index.sync('c', chroma) == (0, 0)
    assert [h[0] for h in index.search('c', 'bravo')] == ['B::1'] and index.search('c', 'zombie') == []


def _retriever(tmp_path, monkeypatch):
    from scripts import keyword_index

    chroma = FakeChroma({
        'A::1': ('agent memory poisoning attack', meta('A', title='Alpha', authors='Rossi')),
        'B::1': ('memory poisoning defense', meta('B', title='Beta', year=2023)),
    })
    retriever = Retriever(collection='c', chroma_dir=str(tmp_path / 'chroma'))
    monkeypatch.setattr(Retriever, 'collection', property(lambda self: chroma))
    monkeypatch.setattr(retriever, 'summary_collection', lambda: None)
    assert keyword_index.index_path(retriever.chroma_dir).parent == tmp_path
    return retriever


def test_retriever_syncs_lists_papers_and_hides_trashed(tmp_path, monkeypatch):
    from kb.catalog import get_catalog

    retriever = _retriever(tmp_path, monkeypatch)
    assert [p['doc_id'] for p in retriever.list_papers()] == ['A', 'B']
    assert [s.doc_id for s in retriever._sparse('memory poisoning', 5, None)] == ['B', 'A'] or \
        {s.doc_id for s in retriever._sparse('memory poisoning', 5, None)} == {'A', 'B'}
    assert retriever.paper_meta('A')['paper_title'] == 'Alpha'

    get_catalog().set_status('A', 'trashed')
    assert [p['doc_id'] for p in retriever.list_papers()] == ['B']
    assert [s.doc_id for s in retriever._sparse('memory poisoning', 5, None)] == ['B']
    assert retriever.resolve_papers('alpha') == []


def test_papers_endpoint_filters_sorts_and_pages(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from kb.api import services
    from kb.api.app import create_app

    retriever = _retriever(tmp_path, monkeypatch)
    monkeypatch.setattr(services, 'retriever_for', lambda *a, **k: retriever)
    monkeypatch.setattr(services, 'notes_status', lambda r, papers: {'A': 'edited'})
    client = TestClient(create_app())

    everything = client.get('/api/papers').json()
    assert everything['total'] == 2 and [p['doc_id'] for p in everything['papers']] == ['A', 'B']
    by_year = client.get('/api/papers?sort=year&order=desc&limit=1').json()
    assert by_year['total'] == 2 and [p['doc_id'] for p in by_year['papers']] == ['A']
    assert [p['doc_id'] for p in client.get('/api/papers?offset=1').json()['papers']] == ['B']
    assert [p['doc_id'] for p in client.get('/api/papers?match=rossi').json()['papers']] == ['A']
    assert [p['doc_id'] for p in client.get('/api/papers?year_max=2024').json()['papers']] == ['B']
    assert [p['doc_id'] for p in client.get('/api/papers?notes=none').json()['papers']] == ['B']
    assert client.get('/api/papers?sort=nope').status_code == 400


def test_papers_endpoint_inventory_filter_and_counts(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from kb.api import services
    from kb.api.app import create_app
    from kb.api.routers import papers

    retriever = _retriever(tmp_path, monkeypatch)
    monkeypatch.setattr(services, 'retriever_for', lambda *a, **k: retriever)
    monkeypatch.setattr(services, 'notes_status', lambda r, listed: {'A': 'edited', 'B': 'generated'})
    monkeypatch.setattr(papers, '_inventory_papers', lambda text: {'B'} if text == 'AgentDojo' else set())
    client = TestClient(create_app())
    data = client.get('/api/papers?inventory=AgentDojo').json()
    assert [p['doc_id'] for p in data['papers']] == ['B'] and data['total'] == 1 and data['library_size'] == 2
    assert data['notes_counts'] == {'edited': 1, 'generated': 1, 'none': 0}

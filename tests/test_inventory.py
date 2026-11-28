import json

import pytest

from scripts import inventory, rag
from scripts.facets import FACETS


def _paper(root, doc_id, title, items, year=2025):
    processed = root / 'folder' / doc_id / 'processed'
    processed.mkdir(parents=True)
    (processed / 'document.json').write_text('{}', encoding='utf-8')
    record = {'doc_id': doc_id, 'title': title, 'year': year, 'content_hash': 'h',
              'facets': {f: items.get(f, []) for f in FACETS}}
    (processed / 'facets.json').write_text(json.dumps(record), encoding='utf-8')


def _item(name, role='evaluation', verified=True, evidence='quote'):
    return {'name': name, 'role': role, 'evidence': evidence, 'section': '4 Experiments', 'verified': verified}


@pytest.fixture
def corpus(tmp_path, monkeypatch):
    monkeypatch.setattr(inventory, 'ALIASES_FILE', tmp_path / 'aliases.json')
    (tmp_path / 'aliases.json').write_text(json.dumps({'metrics': {'ASR': 'Attack Success Rate (ASR)'}}), encoding='utf-8')
    root = tmp_path / 'output'
    _paper(root, 'dojo', 'AgentDojo: A Dynamic Environment', {
        'benchmarks': [_item('AgentDojo', 'introduced'), _item('InjecAgent', 'discussed')],
        'metrics': [_item('ASR', 'reported'), _item('attack success rate', 'reported')]})
    _paper(root, 'camel', 'Defeating Prompt Injections by Design', {
        'benchmarks': [_item('AgentDojo benchmark')],
        'metrics': [_item('Attack Success Rate (ASR)', 'reported'), _item('success rate', 'reported')]})
    _paper(root, 'ghost', 'Ghost paper', {'benchmarks': [_item('Phantom', verified=False)]})
    (root / 'folder' / 'missing' / 'processed').mkdir(parents=True)
    (root / 'folder' / 'missing' / 'processed' / 'document.json').write_text('{}', encoding='utf-8')
    store = inventory.Inventory(root, check_interval=0)
    monkeypatch.setattr(inventory, '_INVENTORY', store)
    return store


def test_canonical_grouping():
    assert inventory.canonical('AgentDojo benchmark') == inventory.canonical('AgentDojo')
    assert inventory.canonical('Attack Success Rate (ASR)') == inventory.canonical('attack success rate')
    assert inventory.canonical('success rate') != inventory.canonical('attack success rate')
    assert inventory.canonical('prompt injection attacks') == inventory.canonical('Prompt Injection')


def test_entries_group_alias_dedupe_and_coverage(corpus):
    benchmarks = corpus.entries('benchmarks')
    dojo = benchmarks[0]
    assert dojo['name'] == 'AgentDojo' and dojo['count'] == 2 and dojo['aliases'] == ['AgentDojo benchmark']
    assert [e['name'] for e in corpus.entries('benchmarks', verified_only=True)] == ['AgentDojo', 'InjecAgent']

    metrics = {e['name']: e for e in corpus.entries('metrics')}
    asr = metrics['Attack Success Rate (ASR)']
    assert asr['count'] == 2 and len(asr['papers']) == 2  # dojo's two spellings merged into one row
    assert 'success rate' in metrics

    assert [e['name'] for e in corpus.entries('benchmarks', query='injecagent')] == ['InjecAgent']
    assert len(corpus.entries('benchmarks', query='prompt injections')) == 1  # matches paper titles too
    assert [e['name'] for e in corpus.entries('benchmarks', doc_ids=['camel'])] == ['AgentDojo']
    coverage = corpus.coverage()
    assert {k: coverage[k] for k in ('extracted', 'total', 'missing')} == {'extracted': 3, 'total': 4, 'missing': ['missing']}
    assert coverage['profile'] == 'agent-security' and coverage['excluded'] == {}
    with pytest.raises(ValueError):
        corpus.entries('models')


def test_inventory_refreshes_when_a_file_changes(corpus, tmp_path):
    assert len(corpus.entries('baselines')) == 0
    path = tmp_path / 'output' / 'folder' / 'ghost' / 'processed' / 'facets.json'
    record = json.loads(path.read_text(encoding='utf-8'))
    record['facets']['baselines'] = [_item('No defense', 'compared')]
    path.write_text(json.dumps(record), encoding='utf-8')
    import os
    os.utime(path, ns=(path.stat().st_mtime_ns + 10**9,) * 2)
    assert [e['name'] for e in corpus.entries('baselines')] == ['No defense']


@pytest.mark.parametrize('question, scoped, facet', [
    ('Tell me all the available benchmark', False, 'benchmarks'),
    ('List all defenses against memory poisoning', False, 'defenses'),
    ('Which datasets are available?', False, 'benchmarks'),
    ('How many attacks are in the corpus?', False, 'attacks'),
    ('What benchmarks does CaMeL use?', False, None),
    ('What benchmarks does it use?', True, 'benchmarks'),
    ('How does CaMeL defend against prompt injection?', False, None),
    ('List all papers on memory', False, None),
])
def test_detect(question, scoped, facet):
    assert inventory.detect(question, scoped=scoped) == facet


def test_exports(corpus):
    rows = corpus.entries('benchmarks')
    csv_text = inventory.to_csv(rows)
    assert csv_text.splitlines()[0].startswith('facet,name,aliases,also_listed_as,papers')
    assert csv_text.count('AgentDojo') >= 2
    md = inventory.to_markdown('benchmarks', rows, corpus.coverage())
    assert '| AgentDojo (AgentDojo benchmark) | 2 |' in md and '3/4 papers' in md


class FakeChunk:
    def __init__(self, content):
        self.content = content


class RecordingModel:
    def __init__(self, reply):
        self.reply, self.messages = reply, None

    def stream(self, messages):
        self.messages = messages
        yield FakeChunk(self.reply)


def test_answer_inventory_sends_every_entry_with_paper_citations(corpus):
    model = RecordingModel('AgentDojo [1, 2] and InjecAgent [1] are the benchmarks. Based on 3/4 papers.')
    result = rag.answer_inventory('List all benchmarks', 'benchmarks', [], None, model)
    system = model.messages[0]['content']
    assert '- AgentDojo (also: AgentDojo benchmark) — 2 paper(s): [1] introduced, [2] evaluation' in system
    assert 'InjecAgent' in system and 'Phantom' not in system  # unverified items are left out
    assert 'Based on 3/4 papers in the corpus inventory (1 not yet extracted).' in system
    assert result.route == 'inventory' and result.facet == 'benchmarks'
    assert [(s.n, s.doc_id) for s in result.sources] == [(1, 'dojo'), (2, 'camel')]
    assert [s.doc_id for s in result.cited] == ['dojo', 'camel']


def test_answer_inventory_compacts_evidence_instead_of_dropping_entries(corpus):
    model = RecordingModel('AgentDojo [1] InjecAgent [1].')
    rag.answer_inventory('List all benchmarks', 'benchmarks', [], None, model, context_chars=50)
    system = model.messages[0]['content']
    assert 'InjecAgent' in system and 'AgentDojo' in system and '"quote"' not in system


def test_answer_question_routes_enumerations_to_inventory(corpus):
    model = RecordingModel('AgentDojo [1].')
    result = rag.answer_question('List all the benchmarks', model=model, retriever=object())
    assert result.route == 'inventory'


def test_broad_route_for_lists_without_a_facet(monkeypatch):
    from scripts.retrieval import Source

    seen = {}

    class Retriever:
        def search(self, query, **kwargs):
            seen.update(kwargs)
            source = Source(doc_id='A', title='Paper A', text='Body', record_id='r1')
            source.n = 1
            return [source]

    model = RecordingModel('Memory papers include A [1]. This may be incomplete.')
    result = rag.answer_chain('List all papers on memory', [], Retriever(), model)
    assert result.route == 'broad' and seen['per_paper'] == 1 and seen['k'] >= 30
    assert 'only the best-matching sample' in model.messages[0]['content']


def test_acronym_links_long_and_short_forms(corpus, tmp_path):
    _paper(tmp_path / 'output', 'math1', 'Math one', {'benchmarks': [_item('Grade School Math 8K (GSM8K)')]})
    _paper(tmp_path / 'output', 'math2', 'Math two', {'benchmarks': [_item('GSM8K')]})
    gsm = [e for e in corpus.entries('benchmarks') if 'GSM8K' in e['name']]
    assert len(gsm) == 1 and gsm[0]['count'] == 2 and gsm[0]['name'] == 'Grade School Math 8K (GSM8K)'


def test_mentions_are_included_with_their_role(corpus, tmp_path):
    path = tmp_path / 'output' / 'folder' / 'ghost' / 'processed' / 'facets.json'
    record = json.loads(path.read_text(encoding='utf-8'))
    record['mentions'] = {'benchmarks': [_item('AgentDojo', 'mentioned')]}
    path.write_text(json.dumps(record), encoding='utf-8')
    import os
    os.utime(path, ns=(path.stat().st_mtime_ns + 10**9,) * 2)
    dojo = corpus.entries('benchmarks')[0]
    assert dojo['count'] == 3 and 'mentioned' in {p['role'] for p in dojo['papers']}


@pytest.mark.parametrize('question, facet, role', [
    ('Which of the article present a new benchmark?', 'benchmarks', 'introduced'),
    ('Which papers propose a defense against memory poisoning?', 'defenses', 'proposed'),
    ('List all the benchmarks used in the corpus', 'benchmarks', 'evaluation'),
    ('Papers that introduce new attacks', 'attacks', 'proposed'),
    ('Which metrics are reported across papers?', 'metrics', None),
])
def test_corpus_questions_and_roles(question, facet, role):
    assert inventory.detect(question) == facet
    assert inventory.detect_role(question, facet) == role


def test_role_answer_lists_papers_and_keeps_flagged_unverified_items(corpus, tmp_path):
    _paper(tmp_path / 'output', 'mpb', 'Memory Poisoning Benchmark', {
        'benchmarks': [_item('MPBench', 'introduced', verified=False), _item('LoCoMo', 'discussed')]})
    model = RecordingModel('2 papers introduce a benchmark: AgentDojo [1], MPBench [2] (unverified).')
    result = rag.answer_question('Which of the articles present a new benchmark?', model=model, retriever=object())
    system = model.messages[0]['content']
    assert result.route == 'inventory' and result.role == 'introduced'
    assert sorted(s.doc_id for s in result.sources) == ['dojo', 'mpb']  # only papers that introduce one
    assert 'MPBench (unverified)' in system and 'LoCoMo' not in system and 'InjecAgent' not in system
    assert 'say "2 papers"' in system and 'flag them' in system


def test_file_checks_are_throttled(corpus, monkeypatch):
    calls = []
    original = inventory.document_paths
    monkeypatch.setattr(inventory, 'document_paths', lambda *a: calls.append(1) or original(*a))
    corpus.check_interval = 60
    corpus._checked_at = float('-inf')
    corpus.entries('benchmarks'), corpus.counts(), corpus.coverage()
    assert len(calls) == 1


def test_group_and_family_keys():
    key, family = inventory.group_key, inventory.family_key
    assert key('Llama Guard') == key('LlamaGuard') == key('LLAMAGUARD')
    assert key('MCP-Guard') == key('MCPGuard') and key('F1 score') == key('F1')
    assert key('Direct Prompt Injections (DPI)') == key('direct prompt injection')
    assert key('Aegis') != key('Aegi')  # single-word names keep their final s
    assert family('Llama-Guard-3-8B') == family('LlamaGuard3') == family('LlamaGuard 2/3') == 'llamaguard'
    assert family('GSM8K') == key('GSM8K') and family('Qwen3Guard') == key('Qwen3Guard')
    assert inventory.is_model_name('GPT-4o') and inventory.is_model_name('Llama-3.1-8B-Instruct')
    assert not inventory.is_model_name('Llama Guard 3') and not inventory.is_model_name('ShieldGemma')


def _record(doc_id, facets, mentions=None):
    return {'doc_id': doc_id, 'title': doc_id.title(), 'year': 2025, 'facets': facets, 'mentions': mentions or {}}


def test_aggregate_merges_versions_votes_categories_and_excludes():
    records = [
        _record('a', {'defenses': [_item('LlamaGuard', 'evaluated', evidence='we run LlamaGuard on'),
                                   _item('Mem0', 'discussed')],
                      'baselines': [_item('GPT-4o', 'compared'), _item('NeMo Guardrails', 'compared')],
                      'benchmarks': [_item('InjecAgent', 'evaluation')]}),
        _record('b', {'defenses': [_item('Llama-Guard-3-8B', 'evaluated', evidence='no name here')],
                      'attacks': [_item('InjecAgent', 'evaluated')],
                      'benchmarks': [_item('InjecAgent', 'introduced'), _item('InjecAgent benchmark', 'evaluation')]},
                {'defenses': [{'name': 'LlamaGuard', 'role': 'mentioned', 'verified': True, 'source': 'scan',
                               'evidence': 'LlamaGuard', 'section': ''}]}),
        _record('c', {'defenses': [_item('Ghost', 'discussed', verified=False)]}),
    ]
    entries, excluded = inventory.aggregate(records, {})
    guard = next(e for e in entries['defenses'] if e['name'] == 'LlamaGuard')
    assert guard['aliases'] == ['Llama-Guard-3-8B'] and guard['count'] == 2
    by_doc = {p['doc_id']: p for p in guard['papers']}
    assert by_doc['a']['check'] == 'name_in_quote' and by_doc['b']['check'] == 'quote'  # best evidence kept
    assert by_doc['b']['roles'] == ['evaluated', 'mentioned'] and by_doc['b']['role'] == 'evaluated'
    assert next(e for e in entries['defenses'] if e['name'] == 'Ghost')['papers'][0]['check'] == 'none'
    assert 'Mem0' not in {e['name'] for e in entries['defenses']}           # profile exclusion
    assert [e['name'] for e in entries['baselines']] == ['NeMo Guardrails']  # evaluated LLM dropped
    assert excluded == {'defenses': 1, 'baselines': 1}
    inj = next(e for e in entries['benchmarks'] if e['name'] == 'InjecAgent')
    assert inj['also_listed_as'] == ['attacks'] and not entries['attacks']   # one kind category, by vote
    # paper b's roles from both categories, strongest first by the benchmarks order
    assert {p['doc_id']: p['roles'] for p in inj['papers']}['b'] == ['introduced', 'evaluation', 'evaluated']
    moved, _ = inventory.aggregate([_record('d', {'benchmarks': [_item('DAN', 'evaluation')]})],
                                   {'_category': {'dan': 'attacks'}})
    assert [e['name'] for e in moved['attacks']] == ['DAN'] and not moved['benchmarks']


def test_suggest_aliases_is_a_review_list(tmp_path, monkeypatch):
    monkeypatch.setattr(inventory, 'ALIASES_FILE', tmp_path / 'none.json')
    root = tmp_path / 'output'
    _paper(root, 'a', 'A', {'attacks': [_item('Foot-In-The-Door', 'evaluated'), _item('Many-Shot Jailbreak', 'evaluated')],
                            'benchmarks': [_item('AIME 2024'), _item('SimpleSafetyTests')]})
    _paper(root, 'b', 'B', {'attacks': [_item('FITD', 'evaluated'), _item('FITD', 'evaluated')],
                            'benchmarks': [_item('AIME 2025'), _item('SimpleSafetyTest')]})
    pairs = {(s['merge'], s['into']) for s in inventory.suggest_aliases(inventory.Inventory(root, check_interval=0))}
    assert ('Foot-In-The-Door', 'FITD') in pairs or ('FITD', 'Foot-In-The-Door') in pairs
    assert not any('AIME' in a for a, _ in pairs)  # different years are different benchmarks

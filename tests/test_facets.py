import json

import pytest

from scripts import facets
from tests.test_pipeline import write_article


def test_normalize_handles_ligatures_hyphens_and_punctuation():
    assert facets.normalize('Eﬃcient  multi-\nturn “Attack” — results') == 'efficient multiturn attack results'


def test_evidence_index_exact_fuzzy_and_missing():
    index = facets.EvidenceIndex([
        ('4 Experiments', 'We evaluate on AgentDojo and InjecAgent, reporting the attack success rate (ASR) per suite.'),
        ('Table 2', 'Defense | ASR | Utility\nSpotlighting | 12.3 | 80.1'),
    ])
    assert index.locate('We evaluate on AgentDojo and InjecAgent') == (True, '4 Experiments')
    assert index.locate('Spotlighting | 12.3') == (True, 'Table 2')
    # one word changed by the model: still >= 90% of the bigrams
    assert index.locate('We evaluate on AgentDojo and InjecAgent, reporting the attack success rate (ASR) per benchmark')[0]
    assert index.locate('We trained on WildJailbreak for three epochs') == (False, '')
    assert index.locate('') == (False, '')


def test_verify_normalizes_roles_dedupes_and_flags():
    index = facets.EvidenceIndex([('Intro', 'We introduce MemBench, a benchmark for memory poisoning.')])
    raw = {'benchmarks': [
        {'name': 'MemBench', 'role': 'Introduced', 'evidence': 'We introduce MemBench, a benchmark'},
        {'name': 'membench', 'role': 'evaluation', 'evidence': 'duplicate'},
        {'name': 'Ghost', 'role': 'weird', 'evidence': 'not in the paper at all here'},
    ]}
    result = facets.verify(raw, index)
    assert [i['name'] for i in result['benchmarks']] == ['MemBench', 'Ghost']
    assert result['benchmarks'][0] == {'name': 'MemBench', 'role': 'introduced', 'section': 'Intro', 'verified': True,
                                       'evidence': 'We introduce MemBench, a benchmark'}
    assert result['benchmarks'][1]['role'] == 'discussed' and not result['benchmarks'][1]['verified']
    assert set(result) == set(facets.FACETS)


def _fake_llm(monkeypatch, *replies):
    from scripts import summarization

    calls = []
    replies = list(replies)

    def fake_with_fallbacks(messages, model, **kwargs):
        calls.append(messages)
        return replies.pop(0), model

    def fake_completion(messages, model, **kwargs):
        calls.append(messages)
        return replies.pop(0)

    monkeypatch.setattr(summarization, 'chat_with_fallbacks', fake_with_fallbacks)
    monkeypatch.setattr(summarization, 'chat_completion', fake_completion)
    return calls


def test_extraction_repairs_invalid_json_and_skips_when_current(tmp_path, monkeypatch):
    document_path = write_article(tmp_path, texts=['We evaluate on AgentDojo with GPT-4o.', 'ASR drops to 2%.'])
    good = json.dumps({'benchmarks': [{'name': 'AgentDojo', 'role': 'evaluation', 'evidence': 'We evaluate on AgentDojo'}],
                       'metrics': [{'name': 'ASR', 'role': 'reported', 'evidence': 'ASR drops to 2%'}]})
    calls = _fake_llm(monkeypatch, '{"benchmarks": "oops"}', good)

    status, record = facets.ensure_facets(document_path, model='gemini:gemini-3.8-flash')
    assert status == 'extracted' and len(calls) == 2  # invalid answer -> one repair call
    assert record['facets']['benchmarks'][0]['verified'] and record['facets']['metrics'][0]['section']
    assert record['stats']['benchmarks'] == {'items': 1, 'unverified': 0}
    assert json.loads(facets.facets_path(document_path).read_text(encoding='utf-8'))['doc_id'] == record['doc_id']

    status, _ = facets.ensure_facets(document_path, model='gemini:gemini-3.8-flash')
    assert status == 'skipped' and len(calls) == 2  # unchanged content: no new call


def test_extraction_fails_cleanly_after_failed_repair(tmp_path, monkeypatch):
    document_path = write_article(tmp_path)
    _fake_llm(monkeypatch, 'not json', 'still not json')
    with pytest.raises(ValueError, match='did not validate'):
        facets.ensure_facets(document_path, model='gemini:gemini-3.8-flash')
    assert not facets.facets_path(document_path).exists()


def test_name_variants_keep_only_distinctive_spellings():
    assert facets.name_variants('Grade School Math 8K (GSM8K)') == ['Grade School Math 8K (GSM8K)', 'Grade School Math 8K', 'GSM8K']
    assert facets.name_variants('AgentDojo') == ['AgentDojo']
    assert facets.name_variants('prompt injection') == []  # common words: never scanned
    assert facets.name_variants('attack success rate (ASR)') == ['attack success rate (ASR)', 'ASR']


def test_looks_like_reference():
    assert facets.looks_like_reference('Q. Zhan, Z. Liang. InjecAgent: Benchmarking indirect prompt injections. 2024.')
    assert facets.looks_like_reference('InjecAgent. arXiv preprint arXiv:2403.02691')
    assert not facets.looks_like_reference('We also compare against InjecAgent (Zhan et al., 2024) on 1,054 cases.')


def test_scan_adds_passing_mentions_but_not_references(tmp_path, monkeypatch):
    first = write_article(tmp_path, name='first', texts=['We evaluate on AgentDojo.', 'Results.'])
    second = write_article(tmp_path, name='second', texts=[
        'Prior work such as AgentDojo studies tool agents.', 'Q. Zhan, Z. Liang. HarmBench: a benchmark. 2024.'])
    item = lambda name: {'name': name, 'role': 'evaluation', 'evidence': 'x', 'section': '', 'verified': True}
    facets.save_facets(first, {'doc_id': 'first', 'facets': {'benchmarks': [item('AgentDojo'), item('HarmBench')]}})
    facets.save_facets(second, {'doc_id': 'second', 'facets': {'benchmarks': []}})

    added = facets.scan_mentions([first, second])
    assert added['benchmarks'] == 1
    mentions = facets.load_facets(second)['mentions']['benchmarks']
    assert [(m['name'], m['role']) for m in mentions] == [('AgentDojo', 'mentioned')]  # HarmBench only in a reference
    assert 'AgentDojo studies tool agents' in mentions[0]['evidence']
    assert facets.load_facets(first)['mentions']['benchmarks'] == []  # already extracted there


def test_incremental_scan_only_searches_new_names_and_keeps_old_mentions(tmp_path):
    item = lambda name: {'name': name, 'role': 'evaluation', 'evidence': 'x', 'section': '', 'verified': True}
    old = write_article(tmp_path, name='old', texts=['We compare with AgentDojo and HarmBench in our study.', 'More.'])
    other = write_article(tmp_path, name='other', texts=['AgentDojo is used here.', 'More.'])
    facets.save_facets(old, {'doc_id': 'old', 'facets': {'benchmarks': []},
                             'mentions': {'benchmarks': [dict(item('AgentDojo'), role='mentioned')]}})
    facets.save_facets(other, {'doc_id': 'other', 'facets': {'benchmarks': [item('AgentDojo')]}})
    new = write_article(tmp_path, name='new', texts=['We introduce HarmBench and also run AgentDojo tasks.', 'More.'])
    facets.save_facets(new, {'doc_id': 'new', 'facets': {'benchmarks': [item('HarmBench')]}})

    added = facets.scan_mentions([old, other, new], changed=[new])
    old_names = [m['name'] for m in facets.load_facets(old)['mentions']['benchmarks']]
    assert old_names == ['AgentDojo', 'HarmBench']  # existing mention kept, new name added
    assert [m['name'] for m in facets.load_facets(new)['mentions']['benchmarks']] == ['AgentDojo']
    assert facets.load_facets(other)['mentions']['benchmarks'] == []  # searched for HarmBench only: no match
    assert added['benchmarks'] == 2


def test_ingest_enabled_defaults_on(monkeypatch):
    monkeypatch.delenv('INGEST_FACETS', raising=False)
    assert facets.ingest_enabled()
    monkeypatch.setenv('INGEST_FACETS', 'false')
    assert not facets.ingest_enabled()

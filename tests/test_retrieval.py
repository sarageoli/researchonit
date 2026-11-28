import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import retrieval  # noqa: E402
from scripts.rag import RagAnswer, build_retrieval_query  # noqa: E402
from scripts.retrieval import Retriever, Source, build_where, format_context, iter_citations  # noqa: E402


def src(record_id, doc_id, text='t', parent='chunk-1', part=0, pages=(1,)):
    return Source(doc_id=doc_id, title=doc_id.upper(), text=text, section='2 Method', pages=list(pages),
                  record_id=record_id, parent_chunk_id=parent, parts=[part])


def test_search_fuses_dense_and_sparse_and_caps_per_paper(monkeypatch):
    dense = [src('a1', 'A', parent='c1'), src('a2', 'A', parent='c2'), src('b1', 'B'), src('a3', 'A', parent='c3')]
    sparse = [src('b1', 'B'), src('c1', 'C'), src('a1', 'A', parent='c1')]
    retriever = Retriever(collection='unused')
    monkeypatch.setattr(retriever, '_dense', lambda q, n, where: [Source(**vars(s)) for s in dense])
    monkeypatch.setattr(retriever, '_sparse', lambda q, n, filters: [Source(**vars(s)) for s in sparse])

    results = retriever.search('q', k=4, per_paper=2)
    # a1 and b1 appear in both lists, so they lead; paper A is capped at 2.
    assert [s.record_id for s in results][:2] in (['a1', 'b1'], ['b1', 'a1'])
    assert sum(1 for s in results if s.doc_id == 'A') == 2
    assert [s.n for s in results] == [1, 2, 3, 4]


def test_adjacent_parts_are_merged_without_overlap(monkeypatch):
    first = src('x0', 'A', text='alpha beta gamma delta epsilon zeta', part=0, pages=(1,))
    second = src('x1', 'A', text='delta epsilon zeta eta theta', part=1, pages=(2,))
    retriever = Retriever(collection='unused')
    monkeypatch.setattr(retriever, '_dense', lambda q, n, where: [second, first])
    results = retriever.search('q', k=5, hybrid=False)
    assert len(results) == 1
    assert results[0].text == 'alpha beta gamma delta epsilon zeta eta theta'
    assert results[0].pages == [1, 2]


def test_build_where_combines_filters():
    assert build_where(None) is None
    assert build_where({'doc_ids': ['A']}) == {'doc_id': {'$in': ['A']}}
    assert build_where({'doc_ids': ['A'], 'year_min': 2024}) == {
        '$and': [{'doc_id': {'$in': ['A']}}, {'year': {'$gte': 2024}}]}


def test_iter_citations_handles_lists_and_ranges():
    assert list(iter_citations('as shown [1], [2, 4] and [5-6]; not [x]')) == [1, 2, 4, 5, 6]


def test_answer_reports_cited_and_invalid_citations():
    sources = [src('a', 'A'), src('b', 'B')]
    for n, s in enumerate(sources, start=1):
        s.n = n
    answer = RagAnswer('q', 'Claim [2]. Another claim [7].', sources)
    assert [s.record_id for s in answer.cited] == ['b']
    assert answer.invalid_citations == [7]


def test_format_context_numbers_blocks():
    source = src('a', 'paper', text='Body text')
    source.n, source.year = 3, 2025
    assert format_context([source]).startswith('[3] PAPER (2025) — 2 Method — p. 1\nExcerpt:\nBody text')


def test_follow_up_queries_include_previous_question():
    history = [{'role': 'user', 'content': 'How does CaMeL defend against prompt injection?'},
               {'role': 'assistant', 'content': '...'}]
    assert build_retrieval_query('What are its limitations?', history).startswith('How does CaMeL')
    long_question = 'Which benchmarks evaluate memory poisoning attacks on LLM agents across many different settings today?'
    assert build_retrieval_query(long_question, history) == long_question


def test_tokenize_keeps_technical_terms():
    assert retrieval.tokenize('GPT-4o on LoCoMo, F1=0.45') == ['gpt-4o', 'locomo', 'f1', '0.45']


def test_explicit_table_reference_is_pinned_when_scoped(monkeypatch, tmp_path):
    from scripts.keyword_index import get_index

    chroma_dir = tmp_path / 'chroma'
    get_index(chroma_dir).replace_documents(
        'chunks', ['A::table-1', 'A::table-2', 'B::table-1'],
        ['Paper: A\nSection: 4\nTable: Table 1: Main\n\n| a |', 'x', 'y'],
        [{'doc_id': 'A', 'type': 'table', 'section_title': 'Table 1: Main results'},
         {'doc_id': 'A', 'type': 'table', 'section_title': 'Table 2: Ablation'},
         {'doc_id': 'B', 'type': 'table', 'section_title': 'Table 1: Other paper'}])
    retriever = Retriever(collection='chunks', chroma_dir=str(chroma_dir))
    retriever._index_ready = True  # no Chroma collection to reconcile with
    monkeypatch.setattr(retriever, '_dense', lambda q, n, where: [src('A::chunk-3', 'A')])
    results = retriever.search('What does Table 1 show?', k=3, hybrid=False, filters={'doc_ids': ['A']})
    assert results[0].record_id == 'A::table-1'
    assert [s.record_id for s in results] == ['A::table-1', 'A::chunk-3']
    # Unscoped questions are left alone ("Table 1" is ambiguous across papers).
    assert retriever._explicit_table_hits('What does Table 1 show?', None) == []


def _unit(doc, cid, role='body', text='x' * 100, kind='section'):
    return Source(doc_id=doc, title=doc, text=text, section=cid, type=kind, section_role=role,
                  parent_chunk_id=cid, record_id=f'{doc}::{cid}')


def test_full_text_context_sends_whole_articles_in_reading_order(monkeypatch):
    retriever = Retriever(collection='unused')
    units = [_unit('A', 'abs', 'abstract'), _unit('A', 's1'), _unit('A', 't1', kind='table'), _unit('A', 's2')]
    monkeypatch.setattr(retriever, 'paper_sections', lambda doc_id: units)
    monkeypatch.setattr(retriever, 'search', lambda *a, **k: (_ for _ in ()).throw(AssertionError('no search needed')))
    result = retriever.full_text_context('q', ['A'], max_chars=10_000)
    assert [s.parent_chunk_id for s in result] == ['abs', 's1', 't1', 's2']
    assert [s.n for s in result] == [1, 2, 3, 4]


def test_full_text_context_keeps_relevant_whole_sections_when_over_budget(monkeypatch):
    retriever = Retriever(collection='unused')
    units = [_unit('A', 'abs', 'abstract'), _unit('A', 's1'), _unit('A', 's2'), _unit('A', 's3')]
    monkeypatch.setattr(retriever, 'paper_sections', lambda doc_id: units)
    monkeypatch.setattr(retriever, 'search', lambda *a, **k: [_unit('A', 's3'), _unit('A', 's1')])
    result = retriever.full_text_context('q', ['A'], max_chars=300)  # room for 3 of 4 units
    assert [s.parent_chunk_id for s in result] == ['abs', 's1', 's3']  # reading order, unrelated s2 dropped
    assert all(len(s.text) == 100 for s in result)  # sections are never truncated


def test_scoped_chain_question_uses_full_text_not_fragments(monkeypatch):
    from scripts import rag

    class Retr:
        def full_text_context(self, query, doc_ids, max_chars, hybrid=True):
            source = _unit('A', 's1', text='Full section text.')
            source.n = 1
            return [source]

        def search(self, *a, **k):
            raise AssertionError('scoped questions must not use fragment search')

    class Model:
        def stream(self, messages):
            assert 'Full section text.' in messages[0]['content']
            yield type('C', (), {'content': 'Grounded answer [1].'})()

    result = rag.answer_chain('q', [], Retr(), Model(), filters={'doc_ids': ['A']})
    assert result.answer == 'Grounded answer [1].'


def test_fresh_install_lists_no_papers_instead_of_failing(tmp_path):
    from scripts.retrieval import Retriever

    retriever = Retriever(collection='empty_chunks', chroma_dir=str(tmp_path / 'chroma'))
    assert retriever.list_papers() == []

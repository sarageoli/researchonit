from scripts import rag
from scripts.retrieval import Source


class FakeChunk:
    def __init__(self, content):
        self.content = content


class FakeModel:
    """Yields scripted streams: a list of chunks or an exception per call."""

    def __init__(self, *scripts):
        self.scripts = list(scripts)
        self.calls = 0

    def stream(self, messages):
        script = self.scripts[self.calls]
        self.calls += 1
        for item in script:
            if isinstance(item, Exception):
                raise item
            yield FakeChunk(item)


class FakeRetriever:
    def search(self, query, **kwargs):
        source = Source(doc_id='A', title='Paper A', text='Body', record_id='r1', section='1 Intro', pages=[1])
        source.n = 1
        return [source]


def test_chain_retries_truncated_answer():
    full = 'Memory poisoning persists across sessions [1]. ' * 12
    model = FakeModel(['Based on the corpus, defenses'], [full])
    result = rag.answer_chain('q', [], FakeRetriever(), model)
    assert model.calls == 2
    assert result.answer == full.strip()
    assert [s.n for s in result.cited] == [1]


def test_chain_retries_after_stream_error_and_keeps_good_answer():
    model = FakeModel(['partial', RuntimeError('503 high demand')], ['Answer with evidence [1].'])
    tokens = []
    result = rag.answer_chain('q', [], FakeRetriever(), model, on_token=tokens.append)
    assert model.calls == 2
    assert result.answer == 'Answer with evidence [1].'
    assert any('retrying' in t for t in tokens)


def test_chain_does_not_retry_short_cited_answer():
    model = FakeModel(['Yes [1].'])
    assert rag.answer_chain('q', [], FakeRetriever(), model).answer == 'Yes [1].'
    assert model.calls == 1


def test_chain_retries_answer_cut_mid_sentence_and_flags_second_cut():
    cut = 'Table 1 compares LoCoMo, MemGPT [1] and the proposed'
    model = FakeModel([cut * 10], [cut])
    result = rag.answer_chain('q', [], FakeRetriever(), model)
    assert model.calls == 2
    assert result.answer.endswith('[the model stopped mid-answer; try again]')

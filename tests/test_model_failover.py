"""Failing fast on overloaded / silent remote models and skipping them for a
while (summaries, facets and chat answers), plus odd citation formats."""

import pytest
import requests

from scripts import model_health, rag, summarization


class FakeResponse:
    def __init__(self, payload=None, status_code=200, text=''):
        self._payload, self.status_code, self.text, self.headers = payload or {}, status_code, text, {}

    def json(self):
        return self._payload


@pytest.fixture
def remote(monkeypatch):
    """Two remote models (A overloaded, B fine) with keys and no waiting."""
    monkeypatch.setenv('OPENROUTER_API_KEY', 'test')
    monkeypatch.setattr(summarization, '_pace', lambda *a: None)
    monkeypatch.setattr(summarization.time, 'sleep', lambda s: None)
    calls = []

    def fake_post(url, json=None, headers=None, timeout=None):
        calls.append(json['model'])
        if json['model'] == 'model-a':
            return FakeResponse(status_code=503, text='{"error": {"code": 503, "message": "high demand"}}')
        return FakeResponse({'choices': [{'message': {'content': 'summary'}}]})

    monkeypatch.setattr(summarization.requests, 'post', fake_post)
    return calls


def test_overloaded_model_hands_over_after_one_retry_and_is_skipped_next_time(remote):
    messages = [{'role': 'user', 'content': 'hi'}]
    text, used = summarization.chat_with_fallbacks(messages, 'openrouter:model-a', fallbacks=['openrouter:model-b'])
    assert (text, used) == ('summary', 'openrouter:model-b')
    assert remote == ['model-a', 'model-a', 'model-b']  # one retry, not SUMMARY_MAX_RETRIES
    assert model_health.cooling('openrouter:model-a')
    remote.clear()
    summarization.chat_with_fallbacks(messages, 'openrouter:model-a', fallbacks=['openrouter:model-b'])
    assert remote == ['model-b']  # the overloaded model is not asked again for a while


def test_a_model_that_never_answers_is_left_after_one_timeout(monkeypatch):
    monkeypatch.setenv('OPENROUTER_API_KEY', 'test')
    monkeypatch.setattr(summarization, '_pace', lambda *a: None)
    calls = []

    def fake_post(url, json=None, headers=None, timeout=None):
        calls.append(timeout)
        raise requests.ReadTimeout('read timed out')

    monkeypatch.setattr(summarization.requests, 'post', fake_post)
    with pytest.raises(summarization.ModelUnavailable):
        summarization.chat_completion([{'role': 'user', 'content': 'hi'}], 'openrouter:slow')
    assert calls == [(10, summarization.SUMMARY_REQUEST_TIMEOUT)]  # no retry on the same model


def test_long_rate_limit_waits_go_to_the_next_model(monkeypatch):
    monkeypatch.setenv('OPENROUTER_API_KEY', 'test')
    monkeypatch.setattr(summarization, '_pace', lambda *a: None)
    slept = []
    monkeypatch.setattr(summarization.time, 'sleep', slept.append)
    monkeypatch.setattr(summarization.requests, 'post', lambda *a, **k: FakeResponse(
        status_code=429, text='{"error": {"details": [{"retryDelay": "55s"}]}}'))
    with pytest.raises(summarization.RateLimited):
        summarization.chat_completion([{'role': 'user', 'content': 'hi'}], 'openrouter:busy')
    assert slept == []  # 56 s > SUMMARY_MAX_RATE_WAIT: no waiting


class FakeChat:
    def __init__(self, name, fail=False):
        self.model, self.fail, self.calls = name, fail, 0

    def stream(self, messages):
        self.calls += 1
        if self.fail:
            raise TimeoutError('no answer')
        yield type('Chunk', (), {'content': 'The answer is here [1].', 'response_metadata': {}})()


class FakeWithFallbacks:
    def __init__(self, primary, *fallbacks):
        self.runnable, self.fallbacks = primary, list(fallbacks)


def test_chat_answers_move_to_the_next_model_and_remember_the_failure():
    a, b = FakeChat('model-a', fail=True), FakeChat('model-b')
    rag._REFS[id(a)], rag._REFS[id(b)] = 'gemini:model-a', 'gemini:model-b'
    model = FakeWithFallbacks(a, b)
    answer, used = rag._stream_answer(model, [{'role': 'user', 'content': 'q'}], valid={1})
    assert answer.startswith('The answer is here') and used == 'model-b'
    assert model_health.cooling('gemini:model-a')
    rag._stream_answer(model, [{'role': 'user', 'content': 'q'}], valid={1})
    assert a.calls == 1  # skipped the second time


def test_odd_citation_formats_become_links():
    assert rag.normalize_citations('A 【1】 B 【2†L3-L9】 C ［4］ D [5] E 【1, 3】') == 'A [1] B [2] C [4] D [5] E [1, 3]'


def test_a_stream_that_never_starts_times_out_but_a_slow_one_is_kept():
    import time

    def silent():
        time.sleep(5)
        yield 'late'

    with pytest.raises(TimeoutError):
        list(rag._first_chunk_within(silent(), 0.2))

    def slow_after_start():
        yield 'a'
        time.sleep(0.4)
        yield 'b'

    assert list(rag._first_chunk_within(slow_after_start(), 0.2)) == ['a', 'b']


def test_agent_tool_errors_are_reported_to_the_model_not_raised():
    class BrokenRetriever:
        def search(self, *a, **k):
            raise ConnectionError('embedding server down')

    tools = {t.name: t for t in rag.build_agent_tools(BrokenRetriever(), rag.SourceRegistry(), None, 6, True)}
    assert tools['search_chunks'].invoke({'query': 'x'}).startswith('Tool error (ConnectionError')

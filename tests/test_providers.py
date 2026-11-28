import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import summarization, vectorstore  # noqa: E402
from scripts.providers import parse_model_ref  # noqa: E402


class FakeResponse:
    def __init__(self, payload=None, status_code=200, text=''):
        self._payload, self.status_code, self.text, self.headers = payload or {}, status_code, text, {}

    def json(self):
        return self._payload


def test_parse_model_ref():
    assert parse_model_ref('gemini:gemini-3.8-flash') == ('gemini', 'gemini-3.8-flash')
    assert parse_model_ref('gemini-3.5-flash-lite') == ('gemini', 'gemini-3.5-flash-lite')
    assert parse_model_ref('openrouter:nvidia/x:free') == ('openrouter', 'nvidia/x:free')
    assert parse_model_ref('nvidia/x:free', 'openrouter') == ('openrouter', 'nvidia/x:free')
    assert parse_model_ref('qwen3:8b', 'ollama') == ('ollama', 'qwen3:8b')


def test_chat_with_fallbacks_switches_provider_on_daily_quota(monkeypatch):
    monkeypatch.setenv('GEMINI_API_KEY', 'g-key')
    monkeypatch.setenv('OPENROUTER_API_KEY', 'o-key')
    calls = []

    def fake_post(url, json=None, headers=None, timeout=None):
        calls.append((url, json['model'], headers['Authorization']))
        if 'generativelanguage' in url:
            return FakeResponse(status_code=429, text='Quota exceeded: GenerateRequestsPerDayPerProjectPerModel-FreeTier')
        return FakeResponse({'choices': [{'message': {'content': 'ok'}}]})

    monkeypatch.setattr(summarization.requests, 'post', fake_post)
    text, used = summarization.chat_with_fallbacks(
        [{'role': 'user', 'content': 'hi'}], 'gemini:gemini-3.8-flash', ['openrouter:some/model:free'], min_interval=0)
    assert (text, used) == ('ok', 'openrouter:some/model:free')
    assert calls[0][0].startswith('https://generativelanguage.googleapis.com/v1beta/openai/chat/completions')
    assert calls[0][1:] == ('gemini-3.8-flash', 'Bearer g-key')
    assert calls[1][1:] == ('some/model:free', 'Bearer o-key')


def test_chat_with_fallbacks_reraises_quota_when_all_exhausted(monkeypatch):
    monkeypatch.setenv('GEMINI_API_KEY', 'g-key')
    monkeypatch.setattr(summarization.requests, 'post', lambda *a, **k: FakeResponse(status_code=429, text='per day quota'))
    with pytest.raises(summarization.DailyQuotaExceeded):
        summarization.chat_with_fallbacks([{'role': 'user', 'content': 'x'}], 'gemini:a', ['gemini:b'], min_interval=0)


def test_gemini_embeddings_use_task_types_and_dimensions(monkeypatch):
    monkeypatch.setenv('GEMINI_API_KEY', 'g-key')
    monkeypatch.setattr(vectorstore, 'EMBED_PROVIDER', 'gemini')
    monkeypatch.setattr(vectorstore, '_pacer', vectorstore.TokenPacer(10**9, 10**6, verbose=False))
    captured = []

    def fake_post(url, json=None, headers=None, timeout=None):
        captured.append((url, json, headers))
        return FakeResponse({'embeddings': [{'values': [3.0, 4.0]} for _ in json['requests']]})

    monkeypatch.setattr(vectorstore.requests, 'post', fake_post)
    vectors = vectorstore.encode_embeddings(['Paper: Demo\nSection: 1 Intro\n\nbody', 'b'], model='gemini-embedding-2')
    url, body, headers = captured[0]
    assert url.endswith('/models/gemini-embedding-2:batchEmbedContents')
    assert headers == {'x-goog-api-key': 'g-key'}
    first = body['requests'][0]
    assert 'taskType' not in first
    assert first['content']['parts'][0]['text'] == 'title: Demo | text: Section: 1 Intro\n\nbody'
    assert body['requests'][1]['content']['parts'][0]['text'] == 'title: none | text: b'
    assert first['outputDimensionality'] == vectorstore.EMBED_DIMENSIONS
    assert vectors == [[0.6, 0.8], [0.6, 0.8]]

    vectorstore.clear_query_cache()
    vectorstore.embed_query('memory poisoning', model='gemini-embedding-2')
    assert captured[-1][1]['requests'][0]['content']['parts'][0]['text'] == 'task: search result | query: memory poisoning'
    vectorstore.gemini_embed_batch(['q'], 'RETRIEVAL_QUERY', model='gemini-embedding-001')
    assert captured[-1][1]['requests'][0]['taskType'] == 'RETRIEVAL_QUERY'


class FakeClock:
    def __init__(self):
        self.now = 1000.0
        self.sleeps = []

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(round(seconds, 2))
        self.now += seconds


def test_token_pacer_waits_for_window_and_adapts(monkeypatch):
    clock = FakeClock()
    monkeypatch.setattr(vectorstore.time, 'monotonic', clock.monotonic)
    monkeypatch.setattr(vectorstore.time, 'sleep', clock.sleep)
    pacer = vectorstore.TokenPacer(tokens_per_minute=1000, requests_per_minute=600, verbose=False)

    pacer.acquire(600)
    pacer.acquire(300)          # fits: 900 <= 1000
    assert sum(clock.sleeps) < 0.5
    pacer.acquire(300)          # 1200 > 1000: wait until the first request leaves the window
    assert 59 < sum(clock.sleeps) < 61

    pacer.rate_limited(10)
    assert pacer.budget == 700
    for _ in range(5):
        pacer.success()
    assert pacer.budget == 770
    for _ in range(50):
        pacer.success()
    assert pacer.budget == 1000  # never above the configured maximum


def test_token_batches_respect_item_and_token_limits():
    texts = ['x' * 350] * 10    # ~108 tokens each
    batches = vectorstore._token_batches(texts, max_items=4, max_tokens=250)
    assert [len(b) for b in batches] == [2, 2, 2, 2, 2]
    assert [len(b) for b in vectorstore._token_batches(texts, max_items=3, max_tokens=10**6)] == [3, 3, 3, 1]


def test_closed_source_presets_and_custom_providers(monkeypatch):
    from scripts import providers

    monkeypatch.setenv('CUSTOM_PROVIDERS', 'bad-name')
    with pytest.raises(ValueError):
        providers._custom_providers()
    monkeypatch.setenv('CUSTOM_PROVIDERS', 'together')
    monkeypatch.setenv('TOGETHER_BASE_URL', 'https://api.together.example/v1')
    monkeypatch.setenv('TOGETHER_API_KEY', 'k')
    monkeypatch.setenv('TOGETHER_CONTEXT', '32000')
    providers._custom_providers()
    try:
        assert providers.parse_model_ref('anthropic:claude-x') == ('anthropic', 'claude-x')
        assert providers.provider_credentials('together') == ('https://api.together.example/v1', 'k')
        assert providers.PROVIDERS['together'].context == 32000
        monkeypatch.delenv('MISTRAL_API_KEY', raising=False)
        assert providers.missing_setting('mistral') == 'MISTRAL_API_KEY'
    finally:
        providers.PROVIDERS.pop('together', None)


def test_discovered_cloud_models_are_listed(monkeypatch):
    from scripts import model_catalog
    from scripts.providers import PROVIDERS

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {'data': [{'id': 'mistral-large-latest'}, {'id': 'mistral-embed'}, {'id': 'mistral-ocr-latest'}]}

    import requests

    monkeypatch.setenv('MISTRAL_API_KEY', 'k')
    monkeypatch.setattr(requests, 'get', lambda *a, **k: Response())
    found = model_catalog._openai_compatible_options('mistral')
    assert [m.ref for m in found] == ['mistral:mistral-large-latest']
    assert found[0].context == PROVIDERS['mistral'].context

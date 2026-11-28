"""Local models (Ollama, OpenAI-compatible servers) and OpenAI: providers,
discovery, context budgets and the chat / embedding clients."""

import pytest

from scripts import model_catalog, summarization, vectorstore
from scripts.providers import parse_model_ref, provider_credentials


class FakeResponse:
    def __init__(self, payload=None, status_code=200, text=''):
        self._payload, self.status_code, self.text, self.headers = payload or {}, status_code, text, {}

    def json(self):
        return self._payload


def test_provider_refs_and_credentials(monkeypatch):
    assert parse_model_ref('ollama:qwen3:8b') == ('ollama', 'qwen3:8b')
    assert parse_model_ref('openai:gpt-5-mini') == ('openai', 'gpt-5-mini')
    assert parse_model_ref('local:my-model') == ('local', 'my-model')
    monkeypatch.setenv('OLLAMA_BASE_URL', 'http://box:11434/')
    assert provider_credentials('ollama') == ('http://box:11434/v1', '')  # keyless, OpenAI API under /v1
    monkeypatch.delenv('LOCAL_LLM_BASE_URL', raising=False)
    with pytest.raises(ValueError, match='LOCAL_LLM_BASE_URL'):
        provider_credentials('local')
    monkeypatch.setenv('LOCAL_LLM_BASE_URL', 'http://localhost:1234/v1')
    assert provider_credentials('local') == ('http://127.0.0.1:1234/v1', '')  # localhost -> IPv4 (kb.config.loopback)
    monkeypatch.delenv('OPENAI_API_KEY', raising=False)
    with pytest.raises(ValueError, match='OPENAI_API_KEY'):
        provider_credentials('openai')


def test_local_server_chat_has_no_key_pacing_or_reasoning(monkeypatch):
    monkeypatch.setenv('LOCAL_LLM_BASE_URL', 'http://localhost:1234/v1')
    monkeypatch.setattr(summarization, '_pace', lambda *a: (_ for _ in ()).throw(AssertionError('no pacing')))
    sent = {}

    def fake_post(url, json=None, headers=None, timeout=None):
        sent.update(url=url, json=json, headers=headers, timeout=timeout)
        return FakeResponse({'choices': [{'message': {'content': 'hello'}}]})

    monkeypatch.setattr(summarization.requests, 'post', fake_post)
    text = summarization.chat_completion([{'role': 'user', 'content': 'hi'}], 'local:mistral', reasoning_effort='low')
    assert text == 'hello' and sent['url'] == 'http://127.0.0.1:1234/v1/chat/completions'
    assert 'Authorization' not in sent['headers'] and 'reasoning' not in sent['json']
    assert 'reasoning_effort' not in sent['json'] and sent['timeout'] == (10, summarization.LOCAL_LLM_TIMEOUT)


def test_openai_chat_sends_key_and_reasoning_effort(monkeypatch):
    monkeypatch.setenv('OPENAI_API_KEY', 'sk-test')
    sent = {}

    def fake_post(url, json=None, headers=None, timeout=None):
        sent.update(url=url, json=json, headers=headers)
        return FakeResponse({'choices': [{'message': {'content': 'ok'}}]})

    monkeypatch.setattr(summarization.requests, 'post', fake_post)
    summarization.chat_completion([{'role': 'user', 'content': 'x'}], 'openai:gpt-5-mini', reasoning_effort='low',
                                  min_interval=0)
    assert sent['url'] == 'https://api.openai.com/v1/chat/completions'
    assert sent['headers']['Authorization'] == 'Bearer sk-test' and sent['json']['reasoning_effort'] == 'low'


def test_ollama_chat_sets_context_format_and_images(monkeypatch):
    monkeypatch.setattr(model_catalog, 'context_window', lambda ref: 16384)
    calls = []

    def fake_post(url, json=None, timeout=None):
        calls.append((url, dict(json)))
        if len(calls) == 1:  # a model without a thinking switch
            return FakeResponse(status_code=400, text='"qwen" does not support thinking')
        return FakeResponse({'message': {'content': '{"a": 1}'}})

    monkeypatch.setattr(summarization.requests, 'post', fake_post)
    messages = [{'role': 'user', 'content': [{'type': 'text', 'text': 'Describe'},
                                             {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,QUJD'}}]}]
    text = summarization.chat_completion(messages, 'ollama:qwen3:8b', json_schema={'type': 'object'}, max_tokens=900)
    assert text == '{"a": 1}'
    url, payload = calls[-1]
    assert url.endswith('/api/chat') and payload['model'] == 'qwen3:8b' and 'think' not in payload
    assert payload['options'] == {'temperature': 0.0, 'num_ctx': 16384, 'num_predict': 900}
    assert payload['format'] == {'type': 'object'} and payload['stream'] is False
    assert payload['messages'] == [{'role': 'user', 'content': 'Describe', 'images': ['QUJD']}]


def test_ollama_chat_explains_missing_model(monkeypatch):
    monkeypatch.setattr(model_catalog, 'context_window', lambda ref: 8192)
    monkeypatch.setattr(summarization.requests, 'post', lambda *a, **k: FakeResponse(status_code=404, text='not found'))
    with pytest.raises(ValueError, match='ollama pull nothing:1b'):
        summarization.chat_completion([{'role': 'user', 'content': 'x'}], 'ollama:nothing:1b')


def test_ollama_discovery_reads_capabilities_and_caps_context(monkeypatch):
    import requests

    shows = {
        'qwen3:8b': {'capabilities': ['completion', 'tools', 'thinking'], 'model_info': {'qwen3.context_length': 40960}},
        'gemma4:e2b': {'capabilities': ['completion', 'vision'], 'model_info': {'gemma4.context_length': 4096}},
        'bge-m3:latest': {'capabilities': ['embedding'], 'model_info': {}},
    }
    monkeypatch.setattr(requests, 'get', lambda url, timeout=None: FakeResponse(
        {'models': [{'name': n, 'details': {'parameter_size': '8B'}} for n in shows]}))
    monkeypatch.setattr(requests, 'post', lambda url, json=None, timeout=None: FakeResponse(shows[json['model']]))
    monkeypatch.setattr(model_catalog, 'OLLAMA_NUM_CTX', 8192)
    found = {o.ref: o for o in model_catalog._ollama_options()}
    assert set(found) == {'ollama:qwen3:8b', 'ollama:gemma4:e2b'}  # embedding model left out
    qwen, gemma = found['ollama:qwen3:8b'], found['ollama:gemma4:e2b']
    assert 'explore' in qwen.tasks and 'vision' not in qwen.tasks and qwen.context == 8192
    assert 'vision' in gemma.tasks and 'explore' not in gemma.tasks and gemma.context == 4096


def test_budgets_follow_the_model_window(monkeypatch):
    local = model_catalog.ModelOption('ollama:small', 'small', '', ('answer', 'summary'), tools=False,
                                      structured_output=True, vision=False, context=8192, free=True)
    monkeypatch.setattr(model_catalog, 'discover', lambda refresh=False: [local])
    assert model_catalog.context_window('ollama:small') == 8192
    chars, output = model_catalog.budget('ollama:small', 8192)
    assert output == 2048 and chars == int((8192 - 2048 - 1000) * model_catalog.CHARS_PER_TOKEN)
    assert model_catalog.budget('gemini:gemini-3.8-flash', 8192)[1] == 8192
    assert model_catalog.find('ollama:small') is local and model_catalog.resolve('ollama:small') == 'ollama:small'

    from scripts import rag
    answer_chars, _ = model_catalog.budget('ollama:small', rag.RAG_MAX_TOKENS, rag.RAG_PROMPT_OVERHEAD_TOKENS)
    assert rag.context_budgets('ollama:small') == (answer_chars, answer_chars) and answer_chars < chars
    assert rag.context_budgets('gemini:gemini-3.8-flash') == (rag.RAG_CONTEXT_CHARS, rag.RAG_FULL_TEXT_CHARS)


def _document(body_chars):
    text = ('Agents are attacked by prompt injection. ' * (body_chars // 41 + 1))[:body_chars]
    return {'_doc_id': 'demo', '_chunks': [{'role': 'body', 'text': text, 'path': '1 Intro'}],
            '_artifacts': {'tables': [{'id': 'table-1', 'caption': 'Table 1: Results', 'markdown': '| a |'}],
                           'figures': []}}


def test_summary_architecture_switches_for_small_windows(monkeypatch):
    monkeypatch.setattr(summarization, 'collect_body_text',
                        lambda document: document['_chunks'][0]['text'])
    monkeypatch.setattr(summarization, 'build_artifacts_block', lambda document, budget, table_max_chars=0: 'T1')
    monkeypatch.setattr(model_catalog, 'context_window', lambda ref: 8192 if ref.startswith('ollama') else 1_000_000)
    paper = _document(60_000)
    assert summarization.choose_summary_architecture(paper, 'ollama:qwen3:8b', 'full_context') == 'map_reduce'
    assert summarization.choose_summary_architecture(paper, 'gemini:gemini-3.8-flash', 'full_context') == 'full_context'
    assert summarization.choose_summary_architecture(paper, 'gemini:x', 'map_reduce') == 'map_reduce'


def test_facets_read_a_long_paper_in_parts(monkeypatch):
    from scripts import facets

    monkeypatch.setattr(summarization, 'collect_body_text', lambda document: document['_chunks'][0]['text'])
    monkeypatch.setattr(summarization, 'build_artifacts_block', lambda document, budget, table_max_chars=0: 'Table 1')
    parts = facets.paper_parts(_document(30_000), 10_000)
    assert len(parts) >= 3 and parts[0].startswith('PAPER TEXT (part 1 of') and 'TABLES AND FIGURES' in parts[-1]
    assert all(len(p) <= 10_000 for p in parts)
    assert len(facets.paper_parts(_document(3_000), 10_000)) == 1
    merged = facets._merge([{'benchmarks': [{'name': 'AgentDojo'}]}, {'benchmarks': [{'name': 'AgentDojo'}]}])
    assert len(merged['benchmarks']) == 2 and merged['attacks'] == []  # verify() removes the repeat


def test_openai_and_local_embeddings(monkeypatch):
    calls = []

    def fake_post(url, json=None, headers=None, timeout=None):
        calls.append((url, json, headers))
        data = [{'index': i, 'embedding': [float(i + 1), 0.0]} for i in range(len(json['input']))]
        return FakeResponse({'data': list(reversed(data))})

    monkeypatch.setattr(vectorstore.requests, 'post', fake_post)
    monkeypatch.setenv('OPENAI_API_KEY', 'sk-test')
    vectors = vectorstore.openai_embed_batch(['a', 'b'], model='text-embedding-3-small', provider='openai')
    assert vectors == [[1.0, 0.0], [2.0, 0.0]]  # back in input order
    url, body, headers = calls[-1]
    assert url == 'https://api.openai.com/v1/embeddings' and body['dimensions'] == vectorstore.EMBED_DIMENSIONS
    assert headers == {'Authorization': 'Bearer sk-test'}

    monkeypatch.setenv('LOCAL_EMBED_BASE_URL', 'http://localhost:1234/v1')
    monkeypatch.delenv('LOCAL_EMBED_API_KEY', raising=False)
    monkeypatch.delenv('LOCAL_LLM_API_KEY', raising=False)
    vectorstore.openai_embed_batch(['a'], model='nomic-embed', provider='local')
    url, body, headers = calls[-1]
    assert url == 'http://127.0.0.1:1234/v1/embeddings' and 'dimensions' not in body and headers == {}

    monkeypatch.setattr(vectorstore, 'EMBED_PROVIDER', 'openai')
    monkeypatch.setattr(vectorstore, 'EMBED_MODEL', 'text-embedding-3-small')
    assert vectorstore.embedding_signature() == f'openai:text-embedding-3-small:{vectorstore.EMBED_DIMENSIONS}'

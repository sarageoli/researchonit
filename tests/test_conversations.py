import json

import pytest

from scripts.conversations import ConversationStore, SOURCE_TEXT_CHARS, make_title


def test_create_append_title_and_history(tmp_path):
    store = ConversationStore(tmp_path)
    chat = store.create(mode='agent')
    assert chat['title'] == 'New conversation' and chat['message_count'] == 0

    entry = store.append(chat['id'], 'How does CaMeL   defend against prompt injection?', 'By design [1].',
                         [{'n': 1, 'title': 'CaMeL', 'text': 'x' * 5000}], model='gemini:gemini-3.8-flash',
                         scope={'doc_id': 'camel', 'title': 'CaMeL'})
    assert entry['title'] == 'How does CaMeL defend against prompt injection?'
    assert entry['message_count'] == 2 and entry['model'] == 'gemini:gemini-3.8-flash'
    assert entry['scope'] == {'doc_id': 'camel', 'title': 'CaMeL'}
    assert store.history(chat['id']) == [
        {'role': 'user', 'content': 'How does CaMeL   defend against prompt injection?'},
        {'role': 'assistant', 'content': 'By design [1].'},
    ]
    stored_source = store.get(chat['id'])['messages'][1]['sources'][0]
    assert len(stored_source['text']) <= SOURCE_TEXT_CHARS + 2

    # Index survives a restart; messages load lazily from the chat file.
    reopened = ConversationStore(tmp_path)
    assert [c['id'] for c in reopened.list()] == [chat['id']]
    assert len(reopened.get(chat['id'])['messages']) == 2


def test_cap_prunes_least_recently_updated(tmp_path):
    store = ConversationStore(tmp_path, max_conversations=3)
    ids = [store.create()['id'] for _ in range(3)]
    store.append(ids[0], 'q', 'a')  # the oldest chat becomes the most recent
    store._index[ids[0]]['updated_at'] = '9999-01-01T00:00:00'
    newest = store.create()['id']
    remaining = {c['id'] for c in store.list()}
    assert len(remaining) == 3 and newest in remaining and ids[0] in remaining
    assert ids[1] not in remaining
    assert not (tmp_path / f'{ids[1]}.json').exists()


def test_messages_per_chat_are_capped(tmp_path):
    store = ConversationStore(tmp_path, max_messages=4)
    chat = store.create()
    for i in range(5):
        store.append(chat['id'], f'q{i}', f'a{i}')
    history = store.history(chat['id'])
    assert [m['content'] for m in history] == ['q3', 'a3', 'q4', 'a4']


def test_rename_delete_and_bad_ids(tmp_path):
    store = ConversationStore(tmp_path)
    chat = store.create()
    assert store.update_meta(chat['id'], title='  Memory poisoning  ')['title'] == 'Memory poisoning'
    store.delete(chat['id'])
    assert store.list() == []
    with pytest.raises(KeyError):
        store.get(chat['id'])
    with pytest.raises(KeyError):
        store.get('../../etc/passwd')
    assert store.history('nope') == []


def test_atomic_writes_leave_no_temp_files(tmp_path):
    store = ConversationStore(tmp_path)
    chat = store.create()
    store.append(chat['id'], 'q', 'a')
    assert not list(tmp_path.glob('.*.tmp'))
    assert json.loads((tmp_path / 'index.json').read_text(encoding='utf-8'))[0]['id'] == chat['id']


def test_legacy_history_is_imported_once(tmp_path):
    legacy = tmp_path / 'chat_history.json'
    legacy.write_text(json.dumps({'messages': [
        {'role': 'user', 'content': 'old question', 'timestamp': '2026-10-01T10:00:00'},
        {'role': 'assistant', 'content': 'old answer', 'sources': [], 'timestamp': '2026-10-01T10:00:05'},
    ]}), encoding='utf-8')
    store = ConversationStore(tmp_path / 'conversations')
    chat_id = store.import_legacy(legacy)
    assert store.get(chat_id)['title'] == 'old question'
    assert store.list()[0]['updated_at'] == '2026-10-01T10:00:05'
    assert store.import_legacy(legacy) is None and len(store.list()) == 1
    assert legacy.exists()


def test_make_title_truncates():
    assert make_title('word ' * 40).endswith('…')
    assert len(make_title('word ' * 40)) <= 60


# ---------------------------------------------------------------------------
# HTTP endpoints
# ---------------------------------------------------------------------------


class FakeResult:
    answer = 'Answer [1].'
    pipeline = 'chain'
    model = 'gemini-3.8-flash'
    fallback = False
    route = 'retrieval'
    facet = ''
    role = ''
    invalid_citations = []
    cited = []

    def to_dict(self):
        return {'question': 'q', 'answer': self.answer, 'sources': []}


@pytest.fixture
def client(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from kb.api import services
    from kb.api.app import create_app

    monkeypatch.setattr(services, 'conversations', ConversationStore(tmp_path / 'conversations'))
    monkeypatch.setattr(services, 'retriever_for', lambda *args, **kwargs: None)
    monkeypatch.setattr(services, 'request_filters', lambda *args, **kwargs: None)
    monkeypatch.setattr(services, 'get_model', lambda ref=None: ref)
    calls = []

    def fake_answer_question(query, history=None, model=None, **kwargs):
        calls.append({'query': query, 'history': history, 'model': model})
        return FakeResult()

    monkeypatch.setattr(services, 'answer_question', fake_answer_question)
    monkeypatch.setenv('GEMINI_API_KEY', 'test')
    client = TestClient(create_app())
    client.calls = calls
    return client


def _stream(client, **body):
    response = client.post('/api/chat/stream', json=body)
    return response, [json.loads(line) for line in response.text.splitlines() if line.strip()]


def test_stream_creates_chat_and_follow_up_uses_its_history(client):
    response, events = _stream(client, query='first question')
    assert response.status_code == 200
    conversation_id = events[0]['conversation_id']
    reply = next(e for e in events if e['event'] == 'response')
    assert reply['conversation']['id'] == conversation_id and reply['model_ref']

    _stream(client, query='and then?', conversation_id=conversation_id)
    assert client.calls[-1]['history'] == [{'role': 'user', 'content': 'first question'},
                                           {'role': 'assistant', 'content': 'Answer [1].'}]
    listed = client.get('/api/conversations').json()
    assert [c['id'] for c in listed['conversations']] == [conversation_id]
    assert listed['conversations'][0]['message_count'] == 4


def test_conversation_endpoints(client):
    created = client.post('/api/conversations', json={'mode': 'agent'})
    assert created.status_code == 201
    chat_id = created.json()['conversation']['id']
    assert client.patch(f'/api/conversations/{chat_id}', json={'title': 'Renamed'}).json()['conversation']['title'] == 'Renamed'
    assert client.get(f'/api/conversations/{chat_id}').json()['conversation']['messages'] == []
    assert client.delete(f'/api/conversations/{chat_id}').status_code == 200
    assert client.get(f'/api/conversations/{chat_id}').status_code == 404
    assert client.post('/api/chat/stream', json={'query': 'q', 'conversation_id': 'abcdefabcdef'}).status_code == 400


def test_model_selection_is_validated(client):
    assert client.post('/api/chat/stream', json={'query': 'q', 'model': 'made-up/model'}).status_code == 400
    agent_no_tools = client.post('/api/chat/stream', json={
        'query': 'q', 'pipeline': 'agent', 'model': 'openrouter:nvidia/nemotron-3-ultra-550b-a55b:free'})
    assert agent_no_tools.status_code == 400
    _stream(client, query='q', model='flash-lite')
    assert client.calls[-1]['model'] == 'gemini:gemini-3.5-flash-lite'


def test_models_endpoint_lists_task_options(client, monkeypatch):
    from scripts import model_catalog

    monkeypatch.setattr(model_catalog, '_openrouter_ids', lambda: None)
    data = client.get('/api/models?task=explore').json()
    refs = [m['ref'] for m in data['models']]
    assert 'gemini:gemini-3.8-flash' in refs
    assert 'openrouter:nvidia/nemotron-3-ultra-550b-a55b:free' not in refs  # no tools for the agent
    assert sum(m['default'] for m in data['models']) == 1
    assert client.get('/api/models?task=nope').status_code == 400

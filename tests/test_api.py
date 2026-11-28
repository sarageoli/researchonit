"""FastAPI app: the routes the UI uses, error shapes and the optional token."""

import pytest
from fastapi.testclient import TestClient

from kb.api.app import create_app
from kb.config import get_settings

# Every path and method of the former Flask app that the UI or clients use.
ROUTES = [
    ('GET', '/'), ('GET', '/health'), ('GET', '/api/status'), ('POST', '/api/retrieve'),
    ('GET', '/api/papers'), ('GET', '/api/papers/{paper:path}/summary'),
    ('GET', '/api/papers/{doc_id}/article'), ('GET', '/api/papers/{doc_id}/info'),
    ('GET', '/api/papers/{doc_id}/artifacts'), ('GET', '/api/papers/{doc_id}/files/{relative:path}'),
    ('GET', '/api/papers/{doc_id}/pdf'), ('GET', '/api/papers/{doc_id}/notes'), ('PUT', '/api/papers/{doc_id}/notes'),
    ('POST', '/api/papers/{doc_id}/notes/images'), ('GET', '/api/papers/{doc_id}/shared/{relative:path}'),
    ('GET', '/api/ingest/options'), ('POST', '/api/ingest'), ('GET', '/api/ingest/jobs'),
    ('GET', '/api/ingest/jobs/{job_id}'), ('DELETE', '/api/ingest/jobs/{job_id}'),
    ('POST', '/api/chat'), ('POST', '/api/chat/stream'),
    ('GET', '/api/conversations'), ('POST', '/api/conversations'), ('GET', '/api/conversations/{conversation_id}'),
    ('PATCH', '/api/conversations/{conversation_id}'), ('DELETE', '/api/conversations/{conversation_id}'),
    ('GET', '/api/models'), ('GET', '/api/inventory'), ('GET', '/api/inventory/export'),
    ('GET', '/api/collections'), ('POST', '/api/clear-cache'),
    ('POST', '/api/v1/chat/completions'), ('GET', '/api/v1/models'),
]


@pytest.fixture
def app():
    return create_app()


def test_every_former_route_is_served(app):
    served = {(method.upper(), path) for path, item in app.openapi()['paths'].items() for method in item}
    served.add(('GET', '/'))  # the page itself is left out of the API schema
    missing = [(m, path) for m, path in ROUTES if (m, path.replace(':path', '')) not in served]
    assert not missing, missing


def test_errors_keep_the_error_body(app):
    client = TestClient(app)
    response = client.get('/api/nothing-here')
    assert response.status_code == 404 and response.json() == {'error': 'Endpoint not found'}
    invalid = client.post('/api/retrieve', json={'query': 'x', 'k': 'many'})
    assert invalid.status_code == 400 and invalid.json()['error'].startswith('Invalid request: k')
    assert client.post('/api/retrieve', json={'query': ' '}).json() == {'error': 'Query required'}


def test_static_files_and_page_are_served(app):
    client = TestClient(app)
    assert client.get('/').headers['content-type'].startswith('text/html')
    assert client.get('/static/js/app.js').status_code == 200


def test_token_protects_the_api_and_sets_a_cookie(monkeypatch):
    monkeypatch.setattr(get_settings(), 'web_ui_token', 's3cret')
    client = TestClient(create_app())
    assert client.get('/health').status_code == 401
    assert client.get('/static/js/app.js').status_code == 200  # assets stay public
    assert client.get('/health', headers={'Authorization': 'Bearer wrong'}).status_code == 401
    assert client.get('/health', headers={'Authorization': 'Bearer s3cret'}).status_code == 200

    opened = client.get('/?token=s3cret', follow_redirects=False)
    assert opened.status_code == 303 and opened.headers['location'] == '/'
    assert client.cookies.get('kb_token') == 's3cret'
    assert client.get('/health').status_code == 200  # the browser now sends the cookie


def test_server_defaults_to_this_machine_only():
    from kb.config import Settings

    assert Settings.model_fields['web_ui_host'].default == '127.0.0.1'

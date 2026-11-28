import io

import pytest

from scripts import ingest_jobs
from scripts.ingest_jobs import IngestError, IngestOptions

PDF = b'%PDF-1.7\nfake paper\n%%EOF'


def test_known_pdf_urls():
    assert ingest_jobs.known_pdf_url('https://arxiv.org/abs/2401.01234v2') == 'https://arxiv.org/pdf/2401.01234v2'
    assert ingest_jobs.known_pdf_url('http://arxiv.org/pdf/2401.01234.pdf') == 'https://arxiv.org/pdf/2401.01234'
    assert ingest_jobs.known_pdf_url('https://openreview.net/forum?id=abc123') == 'https://openreview.net/pdf?id=abc123'
    assert ingest_jobs.known_pdf_url('https://aclanthology.org/2024.acl-long.12/') == \
        'https://aclanthology.org/2024.acl-long.12.pdf'
    assert ingest_jobs.known_pdf_url('https://example.org/paper') is None


def test_page_meta_reads_citation_tags_in_any_attribute_order():
    page = ('<html><head><meta content="/files/p.pdf" name="citation_pdf_url">'
            '<meta name="citation_title" content="Attacks &amp; Defenses"></head></html>')
    assert ingest_jobs.page_meta(page) == {'citation_pdf_url': '/files/p.pdf', 'citation_title': 'Attacks & Defenses'}


def _fake_web(monkeypatch, pages):
    def download(url):
        if url not in pages:
            raise ingest_jobs.requests.ConnectionError(url)
        body, content_type = pages[url]
        return body, content_type, url
    monkeypatch.setattr(ingest_jobs, '_download', download)


def test_fetch_pdf_follows_citation_pdf_url(monkeypatch):
    _fake_web(monkeypatch, {
        'https://pub.org/paper/1': (b'<meta name="citation_pdf_url" content="/paper/1.pdf">'
                                    b'<meta name="citation_title" content="Agent Firewalls">', 'text/html'),
        'https://pub.org/paper/1.pdf': (PDF, 'application/pdf'),
    })
    fetched = ingest_jobs.fetch_pdf('https://pub.org/paper/1')
    assert fetched.data == PDF and fetched.url == 'https://pub.org/paper/1.pdf' and fetched.title == 'Agent Firewalls'


def test_fetch_pdf_falls_back_to_known_layout_and_rejects_html(monkeypatch):
    _fake_web(monkeypatch, {
        'https://arxiv.org/abs/2401.00001': (b'<html>no meta</html>', 'text/html'),
        'https://arxiv.org/pdf/2401.00001': (PDF, 'application/pdf'),
        'https://blog.example/post': (b'<html>hello</html>', 'text/html'),
    })
    assert ingest_jobs.fetch_pdf('https://arxiv.org/abs/2401.00001').data == PDF
    with pytest.raises(IngestError, match='No PDF found'):
        ingest_jobs.fetch_pdf('https://blog.example/post')


def test_suggest_name():
    assert ingest_jobs.suggest_name('https://x.org/a.pdf', override='My Paper.pdf') == 'My_Paper'
    assert ingest_jobs.suggest_name('https://x.org/a.pdf', title='Agent [Safety]: a *survey*?') == 'Agent_Safety_a_survey'
    assert ingest_jobs.suggest_name('https://arxiv.org/pdf/2401.00001v2') == '2401.00001v2'
    assert ingest_jobs.suggest_name('https://x.org/files/camel.pdf') == 'camel'


def test_store_pdf_dedupes_by_content_and_suffixes_name_clashes(tmp_path):
    path, duplicate = ingest_jobs.store_pdf(PDF, 'camel', tmp_path)
    assert path == tmp_path / 'camel.pdf' and not duplicate
    again, duplicate = ingest_jobs.store_pdf(PDF, 'other_name', tmp_path)
    assert again == path and duplicate
    other, duplicate = ingest_jobs.store_pdf(PDF + b'2', 'camel', tmp_path)
    assert other == tmp_path / 'camel_2.pdf' and not duplicate
    with pytest.raises(IngestError):
        ingest_jobs.store_pdf(b'<html>', 'x', tmp_path)


def test_options_to_stages():
    options = IngestOptions.from_dict({'summary_kinds': ['brief', 'technical'], 'summary_model': 'gemini:x',
                                       'facets': False, 'figures': False, 'ocr': True})
    assert options.stages('url') == ['download', 'parse', 'embed', 'summarize']
    assert options.stages('upload') == ['parse', 'embed', 'summarize']
    parse_only = IngestOptions.from_dict({'embed': False, 'summary_kinds': ['brief']})
    assert parse_only.stages('upload') == ['parse', 'facets']
    redo = IngestOptions.from_dict({'actions': ['facets', 'parse'], 'summary_kinds': []})
    assert redo.stages('paper') == ['parse', 'embed', 'facets']  # a re-parse is re-embedded
    assert IngestOptions.from_dict({'actions': 'summarize', 'summary_kinds': ['brief']}).force_summary
    with pytest.raises(IngestError):
        IngestOptions.from_dict({'actions': ['delete']})


@pytest.fixture
def client(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from kb.api import services
    from kb.api.app import create_app
    from kb.scheduler import Scheduler

    # Never started: jobs stay queued.
    monkeypatch.setattr(services, 'scheduler', Scheduler(stages={}, persist=False, source_dir=tmp_path / 'articles'))
    return TestClient(create_app())


def test_ingest_api_validates_and_queues(client, tmp_path):
    assert client.post('/api/ingest', json={'urls': ['ftp://x/y.pdf']}).status_code == 400
    assert client.post('/api/ingest', json={'urls': []}).status_code == 400
    assert client.post('/api/ingest', json={'urls': ['https://x.org/a.pdf'],
                                            'options': {'summary_kinds': ['nope']}}).status_code == 400
    assert client.post('/api/ingest', json={'urls': ['https://x.org/a.pdf'],
                                            'options': {'embed': False, 'summary_kinds': ['brief']}}).status_code == 400

    response = client.post('/api/ingest', json={'urls': ['https://x.org/a.pdf', 'https://x.org/b.pdf']})
    assert response.status_code == 202 and len(response.json()['jobs']) == 2

    bad_upload = client.post('/api/ingest', files={'files': ('notes.txt', io.BytesIO(b'hi'))})
    assert bad_upload.status_code == 400
    upload = client.post('/api/ingest', files={'files': ('paper.pdf', io.BytesIO(PDF))},
                         data={'options': '{"facets": false}'})
    assert upload.status_code == 202 and (tmp_path / 'articles' / 'paper.pdf').is_file()

    jobs = client.get('/api/ingest/jobs').json()['jobs']
    assert len(jobs) == 3 and all(j['status'] == 'queued' for j in jobs)
    assert client.get(f"/api/ingest/jobs/{jobs[0]['id']}").json()['job']['log'] == []
    assert client.delete(f"/api/ingest/jobs/{jobs[0]['id']}").status_code == 200
    assert client.delete(f"/api/ingest/jobs/{jobs[0]['id']}").status_code == 404


def test_ingest_options_endpoint(client):
    data = client.get('/api/ingest/options').json()
    assert 'brief' in data['summary_kinds'] and data['default_summary_kind'] in data['summary_kinds']
    assert data['summary_architectures'] == ['full_context', 'map_reduce']


def test_private_and_loopback_urls_are_refused(monkeypatch):
    from kb import config

    monkeypatch.setattr(config.get_settings(), 'ingest_allow_private_urls', False)
    for url in ('http://127.0.0.1:7860/api/papers', 'http://localhost/x.pdf', 'http://192.168.1.10/a.pdf',
                'http://169.254.169.254/latest/meta-data', 'http://[::1]/a.pdf'):
        with pytest.raises(IngestError, match='local or private'):
            ingest_jobs.check_public_url(url)
    with pytest.raises(IngestError, match='Not a web address'):
        ingest_jobs.check_public_url('file:///etc/passwd')
    # A redirect to a private address is refused at the hop.
    calls = []

    class Redirect:
        is_redirect = True
        headers = {'Location': 'http://127.0.0.1/secret.pdf'}

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def check(url):
        calls.append(url)
        if '127.0.0.1' in url:
            raise IngestError('local or private')

    monkeypatch.setattr(ingest_jobs, 'check_public_url', check)
    monkeypatch.setattr(ingest_jobs.requests, 'get', lambda *a, **k: Redirect())
    with pytest.raises(IngestError, match='local or private'):
        ingest_jobs._download('https://public.example/paper.pdf')
    assert calls == ['https://public.example/paper.pdf', 'http://127.0.0.1/secret.pdf']

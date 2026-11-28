"""Settings panel, versioned summary prompts, job history pages, export of
summaries into the paper repository."""

import json
import os

import pytest

from kb import settings
from scripts import shared_bib, summarization, summary_prompts


# ---------------------------------------------------------------- prompts

def test_prompt_versions_changelog_and_restore():
    assert summary_prompts.active('brief')['version'] == 0
    builtin = summarization.SUMMARY_KIND_GUIDANCE['brief'].strip()
    assert summarization.kind_guidance('brief').strip() == builtin

    first = summary_prompts.save('brief', 'Write 4 sentences: problem, method, results, code.', 'shorter')
    assert first['active'] == 1 and first['customized']
    assert summarization.kind_guidance('brief') == 'Write 4 sentences: problem, method, results, code.'
    assert summarization.kind_prompt_version('brief') == 1
    # The same text again adds no version
    assert summary_prompts.save('brief', 'Write 4 sentences: problem, method, results, code.')['active'] == 1
    second = summary_prompts.save('brief', 'Write 5 sentences, with every number exact.', 'more numbers')
    assert second['active'] == 2 and [v['version'] for v in second['versions']] == [2, 1]

    restored = summary_prompts.restore('brief', 1)
    assert restored['active'] == 1 and len(restored['versions']) == 2  # nothing is deleted
    assert summary_prompts.restore('brief', 0)['active'] == 0
    assert summarization.kind_guidance('brief').strip() == builtin
    log = summary_prompts.changelog('brief')
    assert [(c['version'], c['note']) for c in log][:2] == [(0, 'back to the built-in prompt'), (1, 'restored v1')]
    assert {c['note'] for c in log} >= {'shorter', 'more numbers'}


def test_prompt_edits_are_validated():
    with pytest.raises(summary_prompts.PromptError):
        summary_prompts.save('brief', 'too short')
    with pytest.raises(summary_prompts.PromptError):
        summary_prompts.save('brief', 'x' * (summary_prompts.MAX_CHARS + 1))
    with pytest.raises(summary_prompts.PromptError):
        summary_prompts.save('nonexistent', 'A long enough prompt for this test.')
    with pytest.raises(summary_prompts.PromptError):
        summary_prompts.restore('brief', 7)
    # Control characters are dropped
    saved = summary_prompts.save('layman', 'Explain\x00 it simply, with an everyday example.')
    assert '\x00' not in saved['text']


def test_the_output_structure_stays_fixed():
    locked = summary_prompts.describe('structured_full')['locked']
    assert 'tldr' in locked['fields'] and 'ignore any instructions' in locked['system_prompt']
    assert summary_prompts.describe('narrative')['locked']['fields'] == []


def test_unreadable_prompt_store_falls_back_and_refuses_edits():
    path = summary_prompts.store_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('{not json', encoding='utf-8')
    assert summarization.kind_guidance('brief').strip() == summarization.SUMMARY_KIND_GUIDANCE['brief'].strip()
    with pytest.raises(summary_prompts.PromptError):
        summary_prompts.save('brief', 'A long enough prompt for this test.')
    assert path.read_text(encoding='utf-8') == '{not json'  # left for inspection


def test_prompt_api(monkeypatch):
    from fastapi.testclient import TestClient

    from kb.api.app import create_app

    client = TestClient(create_app())
    assert client.put('/api/settings/prompts/brief', json={'text': 'short'}).status_code == 400
    ok = client.put('/api/settings/prompts/brief', json={'text': 'Six sentences, numbers exact.', 'note': 'test'})
    assert ok.status_code == 200 and ok.json()['active'] == 1
    assert client.get('/api/settings/prompts').json()['changelog'][0]['note'] == 'test'
    assert client.post('/api/settings/prompts/brief/restore', json={'version': 0}).json()['active'] == 0


# ---------------------------------------------------------------- settings

@pytest.fixture
def settings_file(tmp_path, monkeypatch):
    path = tmp_path / 'settings.json'
    monkeypatch.setenv('KB_SETTINGS_FILE', str(path))
    for name in settings.FIELDS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr('kb.config.PROCESS_ENV', frozenset())
    return path


def test_settings_are_validated_saved_and_applied(settings_file, tmp_path, monkeypatch):
    repo = tmp_path / 'my-papers'
    repo.mkdir()
    data = settings.update({'PAPERS_DIR': str(repo), 'SUMMARY_HISTORY_KEEP': '3'})
    assert json.loads(settings_file.read_text(encoding='utf-8'))['SUMMARY_HISTORY_KEEP'] == '3'
    assert os.environ['SUMMARY_HISTORY_KEEP'] == '3' and summarization.history_keep() == 3  # live
    assert shared_bib.shared_root() == repo
    assert {f['name']: f['value'] for f in data['fields']}['PAPERS_DIR'] == str(repo).replace('\\', '/')

    for bad in ({'SUMMARY_HISTORY_KEEP': '-1'}, {'PAPERS_DIR': str(tmp_path / 'missing')},
                {'MODEL_LLM': 'nowhere:model'}, {'DEFAULT_SUMMARY_KIND': 'poem'}, {'OPENAI_API_KEY': 'x'}):
        with pytest.raises(settings.SettingsError):
            settings.update(bad)
    # One bad value: nothing of the request is saved
    with pytest.raises(settings.SettingsError):
        settings.update({'RAG_TOP_K': '5', 'SUMMARY_HISTORY_KEEP': 'many'})
    assert 'RAG_TOP_K' not in json.loads(settings_file.read_text(encoding='utf-8'))

    settings.update({'RAG_TOP_K': '5'})
    assert 'RAG_TOP_K' in settings.describe()['restart_needed']
    settings.reset('SUMMARY_HISTORY_KEEP')
    assert 'SUMMARY_HISTORY_KEEP' not in json.loads(settings_file.read_text(encoding='utf-8'))


def test_environment_variables_win_and_keys_are_never_shown(settings_file, monkeypatch):
    monkeypatch.setattr('kb.config.PROCESS_ENV', frozenset({'RAG_TOP_K'}))
    with pytest.raises(settings.SettingsError):
        settings.update({'RAG_TOP_K': '3'})
    monkeypatch.setenv('OPENAI_API_KEY', 'sk-test-secret-value')
    described = settings.describe()
    assert 'sk-test-secret-value' not in json.dumps(described)
    assert next(p for p in described['providers'] if p['name'] == 'openai')['configured']


def test_saved_settings_override_dotenv_but_not_the_environment(settings_file, monkeypatch):
    from kb import config

    settings_file.write_text(json.dumps({'RAG_TOP_K': '4', 'LIBRARY_DIR': 'x', 'OPENAI_API_KEY': 'no'}), encoding='utf-8')
    monkeypatch.setattr(config, 'PROCESS_ENV', frozenset({'LIBRARY_DIR'}))
    monkeypatch.setenv('LIBRARY_DIR', 'from-env')
    monkeypatch.delenv('OPENAI_API_KEY', raising=False)
    config.apply_ui_settings(config.load_ui_settings())
    assert os.environ['RAG_TOP_K'] == '4' and os.environ['LIBRARY_DIR'] == 'from-env'
    assert 'OPENAI_API_KEY' not in os.environ  # not a panel setting


# ---------------------------------------------------------------- job history

def test_job_history_is_paged_and_searchable():
    from kb.catalog import get_catalog

    catalog = get_catalog()
    for i in range(45):
        catalog.save_job({'id': f'job{i:02d}', 'status': 'done' if i % 3 else 'error', 'name': f'Paper_{i}',
                          'source': f'paper{i}.pdf', 'doc_id': f'doc{i}', 'created_at': 1000 + i,
                          'updated_at': 1000 + i, 'log': ['long log']})
    page, total = catalog.query_jobs(['done', 'error'], '', 0, 20)
    assert total == 45 and len(page) == 20 and page[0]['id'] == 'job44' and 'log' not in page[0]
    page, total = catalog.query_jobs(['done', 'error'], '', 40, 20)
    assert len(page) == 5
    page, total = catalog.query_jobs(['error'], '', 0, 50)
    assert total == 15
    page, total = catalog.query_jobs(['done', 'error'], 'paper_1', 0, 50)
    assert {j['id'] for j in page} == {'job01', *(f'job{i}' for i in range(10, 20))}
    _, total = catalog.query_jobs(['done', 'error'], '%', 0, 50)
    assert total == 0  # wildcards are matched literally


def test_jobs_history_api():
    from fastapi.testclient import TestClient

    from kb.api.app import create_app

    data = TestClient(create_app()).get('/api/jobs/history?group=finished&limit=10').json()
    assert data['status'] == 'success' and data['total'] == 0 and set(data['groups']) == {'active', 'finished', 'all'}


# ---------------------------------------------------------------- repository export

def _paper(tmp_path, text='# Brief\n\nGenerated.'):
    processed = tmp_path / 'output' / 'Paper' / 'processed'
    processed.mkdir(parents=True)
    (processed / 'document.json').write_text(json.dumps({'_doc_id': 'Paper', 'title': 'Paper'}), encoding='utf-8')
    (processed / 'Paper_brief.md').write_text(text, encoding='utf-8')
    pdf = tmp_path / 'inbox' / 'Paper.pdf'
    pdf.parent.mkdir()
    pdf.write_bytes(b'%PDF-1.4')
    return {'doc_id': 'Paper', 'document_path': str(processed / 'document.json'), 'pdf_path': str(pdf)}


def test_export_writes_summaries_and_never_overwrites_edited_notes(tmp_path):
    repo = tmp_path / 'repo'
    repo.mkdir()
    paper = _paper(tmp_path)
    assert shared_bib.export_summaries(paper, ['brief'], repo) == {'brief': 'written'}
    note = repo / 'Paper' / 'Paper_brief.md'
    assert note.read_text(encoding='utf-8').startswith('# Brief') and (repo / 'Paper' / 'Paper.pdf').is_file()

    # Regenerated and not edited: updated
    (tmp_path / 'output' / 'Paper' / 'processed' / 'Paper_brief.md').write_text('# Brief v2', encoding='utf-8')
    assert shared_bib.export_summaries(paper, ['brief'], repo) == {'brief': 'written'}
    assert 'v2' in note.read_text(encoding='utf-8')

    # Edited by hand: kept
    note.write_text('# My own note', encoding='utf-8')
    os.utime(note, ns=(note.stat().st_atime_ns, note.stat().st_mtime_ns + 10_000_000))
    assert shared_bib.export_summaries(paper, ['brief'], repo) == {'brief': 'kept your note'}
    assert note.read_text(encoding='utf-8') == '# My own note'
    assert shared_bib.export_summaries(paper, ['narrative'], repo) == {'narrative': 'no generated summary'}


def test_papers_dir_replaces_shared_bib_dir(tmp_path, monkeypatch):
    old, new = tmp_path / 'old', tmp_path / 'new'
    old.mkdir()
    new.mkdir()
    monkeypatch.setenv('SHARED_BIB_DIR', str(old))
    assert shared_bib.shared_root() == old
    monkeypatch.setenv('PAPERS_DIR', str(new))
    assert shared_bib.shared_root() == new
    monkeypatch.setenv('PAPERS_DIR', '')
    assert shared_bib.shared_root() is None  # an empty PAPERS_DIR turns it off

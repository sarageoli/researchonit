"""PDF resolution (shared bib first), library sync classification, summary history."""

import hashlib
import json
from pathlib import Path

import pytest

from kb import pdfs


def _pdf(path: Path, body: bytes = b'one') -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b'%PDF-1.4 ' + body)
    return path


def _entry(source: Path, output: Path, digest: str, embed: str = 'completed') -> dict:
    return {'source': str(source), 'title': source.stem,
            'stages': {'parse': {'status': 'completed', 'output_path': str(output), 'content_hash': digest},
                       'embed': {'status': embed}}}


@pytest.fixture
def folders(tmp_path, monkeypatch):
    library, shared = tmp_path / 'library', tmp_path / 'shared'
    library.mkdir()
    shared.mkdir()
    monkeypatch.setenv('LIBRARY_DIR', str(library))
    monkeypatch.setenv('SHARED_BIB_DIR', str(shared))
    return library, shared


def test_shared_original_wins_over_the_library_copy(folders):
    library, shared = folders
    local = _pdf(library / 'AgentBound.pdf')
    original = _pdf(shared / 'agentBound' / 'AgentBound.pdf')
    location = pdfs.resolve_pdf('AgentBound', str(local))
    assert location.origin == 'shared' and location.path == original


def test_library_copy_and_moved_file_fallbacks(folders, tmp_path):
    library, _ = folders
    local = _pdf(library / 'Paper.pdf')
    assert pdfs.resolve_pdf('Paper', str(local)).origin == 'library'
    # recorded path of a folder that no longer exists: found by name in the library
    gone = tmp_path / 'elsewhere' / 'Paper.pdf'
    assert pdfs.resolve_pdf('Paper', str(gone)).path == local


def test_missing_pdf_says_why(folders, tmp_path, monkeypatch):
    monkeypatch.setenv('SHARED_BIB_DIR', '')
    location = pdfs.resolve_pdf('Nope', str(tmp_path / 'Nope.pdf'))
    assert not location.exists and location.origin == 'missing'
    assert 'does not exist' in location.reason and 'PAPERS_DIR' in location.reason


def test_scan_classifies_by_content_hash(folders, tmp_path):
    library, shared = folders
    done = _pdf(library / 'Done.pdf', b'done')
    renamed = _pdf(shared / 'x' / 'DoneRenamed.pdf', b'done')        # same bytes, other name
    changed = _pdf(library / 'Changed.pdf', b'new version')
    _pdf(library / 'Fresh.pdf', b'fresh')
    half = _pdf(library / 'Half.pdf', b'half')
    out = tmp_path / 'out'
    entries = [
        _entry(done, out / 'Done' / 'processed' / 'document.json', hashlib.sha256(done.read_bytes()).hexdigest()),
        _entry(library / 'Changed.pdf', out / 'Changed' / 'processed' / 'document.json', 'old-hash'),
        _entry(half, out / 'Half' / 'processed' / 'document.json', hashlib.sha256(half.read_bytes()).hexdigest(),
               embed='error'),
        _entry(tmp_path / 'gone' / 'Lost.pdf', out / 'Lost' / 'processed' / 'document.json', 'lost-hash'),
    ]
    summaries = out / 'Done' / 'processed' / 'summaries'
    summaries.mkdir(parents=True)
    (summaries / 'brief.json').write_text('{}', encoding='utf-8')

    result = pdfs.scan_library(entries, set())
    status = {Path(i['path']).name: i for i in result['items']}
    assert status['DoneRenamed.pdf']['summaries'] == ['brief']
    # the shared copy is scanned first (the original), so the library file is the duplicate
    assert status['DoneRenamed.pdf']['status'] == 'processed'
    assert status['Done.pdf']['status'] == 'duplicate'
    assert status['Changed.pdf']['status'] == 'modified' and status['Changed.pdf']['doc_id'] == 'Changed'
    assert status['Fresh.pdf']['status'] == 'new'
    assert status['Half.pdf']['status'] == 'pending'
    assert [m['doc_id'] for m in result['missing']] == ['Lost']
    assert result['counts']['new'] == 1 and result['counts']['duplicate'] == 1


def test_trashed_paper_is_reported(folders, tmp_path):
    library, _ = folders
    pdf = _pdf(library / 'Old.pdf', b'old')
    entry = _entry(pdf, tmp_path / 'o' / 'Old' / 'processed' / 'document.json',
                   hashlib.sha256(pdf.read_bytes()).hexdigest())
    assert pdfs.scan_library([entry], {'Old'})['items'][0]['status'] == 'trashed'


def test_regenerated_summary_keeps_the_previous_version(tmp_path):
    from scripts import summarization

    document = {'_document_path': str(tmp_path / 'processed' / 'document.json')}
    first = {'kind': 'brief', 'model': 'a', 'generated_at': '2026-01-02T03:04:05+00:00', 'raw_text': 'v1'}
    second = {'kind': 'brief', 'model': 'b', 'generated_at': '2026-02-02T03:04:05+00:00', 'raw_text': 'v2'}
    summarization.save_summary_json(document, first)
    summarization.save_summary_json(document, second)
    current = json.loads((tmp_path / 'processed' / 'summaries' / 'brief.json').read_text(encoding='utf-8'))
    assert current['raw_text'] == 'v2'
    versions = summarization.summary_versions(tmp_path / 'processed')
    assert [v['model'] for v in versions['brief']] == ['a']
    version = versions['brief'][0]['version']
    assert summarization.load_summary_version(tmp_path / 'processed', 'brief', version)['raw_text'] == 'v1'
    assert summarization.load_summary_version(tmp_path / 'processed', 'brief', '../../x') is None


def test_sync_api_lists_files_and_refuses_unscanned_paths(folders, monkeypatch):
    from fastapi.testclient import TestClient

    from kb.api.app import create_app
    from kb.api import services

    library, _ = folders
    fresh = _pdf(library / 'Fresh.pdf', b'fresh')
    submitted = []
    monkeypatch.setattr(services.scheduler, 'submit_file', lambda path, options: submitted.append((path, options))
                        or type('J', (), {'to_dict': lambda self: {'pdf': str(path)}})())
    client = TestClient(create_app())
    listing = client.get('/api/library/sync').json()
    assert [i['status'] for i in listing['items']] == ['new']

    outside = client.post('/api/library/sync', json={'paths': ['C:/Windows/evil.pdf']}).json()
    assert outside['skipped'] and not submitted
    only_summary = client.post('/api/library/sync', json={'paths': [str(fresh)], 'stages': 'summarize'}).json()
    assert 'not parsed yet' in only_summary['skipped'][0]['reason'] and not submitted
    both = client.post('/api/library/sync', json={'paths': [str(fresh)], 'stages': 'both',
                                                  'summary_kinds': ['brief']}).json()
    assert len(both['jobs']) == 1 and submitted[0][1].summary_kinds == ['brief']

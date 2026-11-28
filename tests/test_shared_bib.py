import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import shared_bib  # noqa: E402


def make_paper(tmp_path, doc_id='AgentBound', narrative='Generated narrative.'):
    """A parsed paper under output/ with a PDF and an exported narrative summary."""
    article = tmp_path / 'output' / doc_id
    (article / 'processed').mkdir(parents=True)
    (article / 'extracted' / 'figures').mkdir(parents=True)
    (article / 'extracted' / 'figures' / 'figure2.png').write_bytes(b'png-bytes')
    (article / 'extracted' / 'article.md').write_text(
        '## Title\n\nIntro.\n\n<!-- image -->\n\nFigure 1: Overview.\n', encoding='utf-8')
    document = article / 'processed' / 'document.json'
    document.write_text(json.dumps({'title': doc_id, 'chunks': []}), encoding='utf-8')
    if narrative:
        (article / 'processed' / f'{doc_id}_narrative.md').write_text(narrative, encoding='utf-8')
    pdf = tmp_path / 'bib' / f'{doc_id}.pdf'
    pdf.parent.mkdir(exist_ok=True)
    pdf.write_bytes(b'%PDF-1.4 test')
    return {'doc_id': doc_id, 'pdf_path': str(pdf), 'document_path': str(document)}


@pytest.fixture
def root(tmp_path):
    shared = tmp_path / 'sharedBib'
    shared.mkdir()
    return shared


def test_find_folder_matches_case_and_pdf_stem(root):
    (root / 'agentBound').mkdir()
    (root / 'cognitiveFirewallWeb').mkdir()
    (root / 'cognitiveFirewallWeb' / 'cognitiveFirewall.pdf').write_bytes(b'x')
    assert shared_bib.find_folder(root, 'AgentBound').name == 'agentBound'
    assert shared_bib.find_folder(root, 'cognitiveFirewall').name == 'cognitiveFirewallWeb'
    assert shared_bib.find_folder(root, 'missingPaper') is None


def test_note_names_follow_existing_files(root):
    folder = root / 'agentBound'
    folder.mkdir()
    (folder / 'AgentBound.pdf').write_bytes(b'x')
    assert shared_bib.note_path(folder, 'AgentBound', 'narrative').name == 'AgentBound_narrative.md'
    (folder / 'Custom_structured_full.md').write_text('x', encoding='utf-8')
    assert shared_bib.note_path(folder, 'AgentBound', 'narrative').name == 'Custom_narrative.md'
    with pytest.raises(ValueError):
        shared_bib.note_path(folder, 'AgentBound', '../evil')


def test_first_save_creates_folder_copies_pdf_and_figures(tmp_path, root):
    paper = make_paper(tmp_path)
    note = shared_bib.read_note(paper, 'narrative', root)
    assert note['source'] == 'generated' and note['content'] == 'Generated narrative.'
    assert note['in_shared_bib'] is False and note['writable'] is True

    saved = shared_bib.write_note(paper, 'narrative', 'Mine ==highlight==\n\n![f](img/figure2.png)', None, root)
    folder = root / 'AgentBound'
    assert (folder / 'AgentBound.pdf').read_bytes() == b'%PDF-1.4 test'
    assert (folder / 'AgentBound_narrative.md').read_text(encoding='utf-8').startswith('Mine ==highlight==')
    assert (folder / 'img' / 'figure2.png').read_bytes() == b'png-bytes'
    again = shared_bib.read_note(paper, 'narrative', root)
    assert again['source'] == 'shared' and again['mtime'] == saved['mtime']


def test_conflict_when_file_changed_elsewhere_and_no_backup_on_save(tmp_path, root):
    paper = make_paper(tmp_path)
    first = shared_bib.write_note(paper, 'narrative', 'v1', None, root)
    path = Path(first['path'])
    path.write_text('edited in Obsidian', encoding='utf-8')
    os.utime(path, ns=(int(first['mtime']) + 5_000_000_000, int(first['mtime']) + 5_000_000_000))

    with pytest.raises(shared_bib.Conflict) as excinfo:
        shared_bib.write_note(paper, 'narrative', 'v2 from UI', first['mtime'], root)
    assert excinfo.value.content == 'edited in Obsidian'
    assert path.read_text(encoding='utf-8') == 'edited in Obsidian'  # untouched

    shared_bib.write_note(paper, 'narrative', 'v2 from UI', excinfo.value.mtime, root)
    assert path.read_text(encoding='utf-8') == 'v2 from UI'
    assert sorted(p.name for p in path.parent.iterdir() if p.is_file()) == ['AgentBound.pdf', 'AgentBound_narrative.md']


def test_note_appearing_after_load_is_a_conflict(tmp_path, root):
    paper = make_paper(tmp_path)
    folder = shared_bib.ensure_folder(root, 'AgentBound', paper['pdf_path'])
    (folder / 'AgentBound_narrative.md').write_text('created elsewhere', encoding='utf-8')
    with pytest.raises(shared_bib.Conflict):
        shared_bib.write_note(paper, 'narrative', 'mine', None, root)


def test_images_follow_existing_numbering_and_paths_are_safe(tmp_path, root):
    paper = make_paper(tmp_path)
    assert shared_bib.save_image(paper, b'1', 'png', root) == 'img/image.png'
    assert shared_bib.save_image(paper, b'2', 'png', root) == 'img/image-1.png'
    with pytest.raises(ValueError):
        shared_bib.save_image(paper, b'x', 'exe', root)
    folder = root / 'AgentBound'
    for bad in ('../secret.txt', '/etc/passwd', 'C:/Windows/win.ini', 'img/../../x'):
        with pytest.raises(ValueError):
            shared_bib.safe_join(folder, bad)
    assert shared_bib.shared_file(paper, 'img/image-1.png', root).read_bytes() == b'2'
    # figures not copied yet fall back to the extracted figure
    assert shared_bib.shared_file(paper, 'img/figure2.png', root).read_bytes() == b'png-bytes'


def test_unconfigured_shared_bib_is_read_only(tmp_path):
    paper = make_paper(tmp_path)
    assert shared_bib.shared_root('') is None
    assert shared_bib.read_note(paper, 'narrative', None)['writable'] is False
    with pytest.raises(PermissionError):
        shared_bib.write_note(paper, 'narrative', 'x', None, None)


# ---------------------------------------------------------------------------
# HTTP endpoints
# ---------------------------------------------------------------------------


@pytest.fixture
def client(tmp_path, root, monkeypatch):
    from fastapi.testclient import TestClient

    from kb.api import services
    from kb.api.app import create_app

    paper = make_paper(tmp_path)
    record = {**paper, 'title': 'Agent Bound', 'year': 2026, 'authors': '',
              'article_dir': Path(paper['document_path']).parent.parent}
    monkeypatch.setattr(services, 'paper_record', lambda doc_id: record if doc_id == 'AgentBound' else None)
    monkeypatch.setenv('SHARED_BIB_DIR', str(root))
    return TestClient(create_app())


def test_article_endpoint_links_figures(client):
    data = client.get('/api/papers/AgentBound/article').json()
    assert '![Figure 1: Overview.](/api/papers/AgentBound/files/extracted/figures/figure1.png)' in data['markdown']
    assert data['outline'][0]['title'] == 'Title'
    assert client.get('/api/papers/Unknown/article').status_code == 404
    # The client normalizes the URL to /api/papers/secret: never a file.
    assert client.get('/api/papers/AgentBound/files/../../secret').status_code in (400, 404, 405)


def test_notes_round_trip_and_conflict(client, root):
    note = client.get('/api/papers/AgentBound/notes?kind=narrative').json()
    assert note['source'] == 'generated'
    saved = client.put('/api/papers/AgentBound/notes', json={'kind': 'narrative', 'content': 'v1', 'base_mtime': None})
    assert saved.status_code == 200
    mtime = saved.json()['mtime']
    stale = client.put('/api/papers/AgentBound/notes', json={'kind': 'narrative', 'content': 'v2', 'base_mtime': '1'})
    assert stale.status_code == 409 and stale.json()['content'] == 'v1'
    ok = client.put('/api/papers/AgentBound/notes', json={'kind': 'narrative', 'content': 'v2', 'base_mtime': mtime})
    assert ok.status_code == 200
    assert (root / 'AgentBound' / 'AgentBound_narrative.md').read_text(encoding='utf-8') == 'v2'


def test_notes_status_one_scan(tmp_path, root):
    edited = make_paper(tmp_path, 'AgentBound')
    generated = make_paper(tmp_path, 'CaMeL')
    bare = make_paper(tmp_path, 'Plain', narrative='')
    shared_bib.write_note(edited, 'narrative', 'my notes', None, root)
    # Folder named differently from the doc_id, matched by its PDF stem.
    (root / 'camelFolder').mkdir()
    (root / 'camelFolder' / 'CaMeL.pdf').write_bytes(b'%PDF')
    status = shared_bib.notes_status([edited, generated, bare], root)
    assert status == {'AgentBound': 'edited', 'CaMeL': 'generated', 'Plain': None}
    assert shared_bib.notes_status([edited], None) == {'AgentBound': 'generated'}


# ---------------------------------------------------------------------------
# [figure-N] / [table-N] references in summaries
# ---------------------------------------------------------------------------

ARTIFACTS = {
    'figure-4': {'kind': 'figure', 'number': '3', 'caption': 'Fig. 3. Threat [taxonomy].', 'file': 'figure4.png', 'markdown': ''},
    'figure-1': {'kind': 'figure', 'number': None, 'caption': '', 'file': 'figure1.png', 'markdown': ''},
    'table-1': {'kind': 'table', 'number': '1', 'caption': 'Table 1. Surveys.', 'file': 'table1.md', 'markdown': '| a | b |\n|---|---|\n| 1 | 2 |'},
    'table-2': {'kind': 'table', 'number': '2', 'caption': 'Table 2. Data.', 'file': 'table2.md', 'markdown': '| c |\n|---|\n| 3 |'},
    'table-3': {'kind': 'table', 'number': '3', 'caption': 'Table 3. Model.', 'file': 'table3.md', 'markdown': ''},
}
REF_CASES = [
    # labelled reference: the id disappears, the figure follows the paragraph
    ('Threats are shown in Figure 3 (`[figure-4]`). More text.\n\nNext paragraph.',
     'Threats are shown in Figure 3. More text.\n\n![Fig. 3. Threat (taxonomy).](img/figure4.png)\n\nNext paragraph.'),
    # bare reference in parentheses gets a readable label; embedded once only
    ('User interface ([table-1]). Again ([table-1]).',
     'User interface (Table 1). Again (Table 1).\n\n**Table 1. Surveys.**\n\n| a | b |\n|---|---|\n| 1 | 2 |'),
    # ranges expand, and an artifact without a number still renders
    ('Tables 1 through 3 (`[table-1]`–`[table-3]`) and an overview [figure-1].',
     'Tables 1 through 3 and an overview figure.\n\n**Table 1. Surveys.**\n\n| a | b |\n|---|---|\n| 1 | 2 |'
     '\n\n**Table 2. Data.**\n\n| c |\n|---|\n| 3 |\n\n*Table 3. Model.*\n\n![Figure](img/figure1.png)'),
    # unknown ids and code fences are left alone
    ('See [figure-9].\n\n```\n[figure-4]\n```', 'See [figure-9].\n\n```\n[figure-4]\n```'),
]


@pytest.mark.parametrize('markdown, expected', REF_CASES)
def test_embed_artifact_refs(markdown, expected):
    assert shared_bib.embed_artifact_refs(markdown, ARTIFACTS) == expected


def test_embed_artifact_refs_matches_the_preview_javascript(tmp_path):
    """reader.js mirrors embed_artifact_refs for already-saved notes: same output."""
    import shutil
    import subprocess

    node = shutil.which('node')
    if not node:
        pytest.skip('node is not installed')
    source = (Path(__file__).resolve().parents[1] / 'static' / 'js' / 'reader.js').read_text(encoding='utf-8')
    start, end = source.index('  const REF = '), source.index('  function schedulePreview()')
    script = tmp_path / 'refs.js'
    script.write_text(source[start:end] + '\nconst cases = ' + json.dumps([c[0] for c in REF_CASES]) +
                      ';\nconst index = ' + json.dumps(ARTIFACTS) +
                      ';\nprocess.stdout.write(JSON.stringify(cases.map((c) => embedArtifactRefs(c, index))));\n',
                      encoding='utf-8')
    output = subprocess.run([node, str(script)], capture_output=True, text=True, encoding='utf-8', check=True).stdout
    assert json.loads(output) == [c[1] for c in REF_CASES]


def test_generated_markdown_embeds_referenced_figures(tmp_path, monkeypatch):
    paper = make_paper(tmp_path, narrative='As shown in Figure 1 (`[figure-1]`), the agent is bounded.')
    monkeypatch.setattr(shared_bib, 'artifact_index', lambda document: {
        'figure-1': {'kind': 'figure', 'number': '1', 'caption': 'Figure 1: Overview.', 'file': 'figure1.png', 'markdown': ''}})
    markdown = shared_bib.generated_markdown(paper['document_path'], 'narrative')
    assert '[figure-1]' not in markdown and '](img/figure1.png)' in markdown


def test_info_endpoint_gives_article_selector_and_files(client, tmp_path, monkeypatch):
    from scripts.manifest_manager import ManifestManager

    manager = ManifestManager()  # the (test) catalog in DATA_DIR
    manager.add_entry(str(tmp_path / 'bib' / 'Other.pdf'), 'file', 'Other')
    manager.add_entry(str(tmp_path / 'bib' / 'AgentBound.pdf'), 'file', 'AgentBound').mark_parse_completed(
        str(tmp_path / 'output' / 'AgentBound' / 'processed' / 'document.json'), 'hash')
    manager.save()
    summaries = tmp_path / 'output' / 'AgentBound' / 'processed' / 'summaries'
    summaries.mkdir()
    (summaries / 'narrative.json').write_text(json.dumps({'model': 'gemini:gemini-3.8-flash', 'generated_at': '2026-10-08T10:00:00Z'}), encoding='utf-8')

    data = client.get('/api/papers/AgentBound/info').json()
    assert data['selector'] == 'AgentBound'
    assert data['pdf']['name'] == 'AgentBound.pdf' and data['pdf']['exists']
    assert data['summaries'] == [{'kind': 'narrative', 'file': str(summaries / 'narrative.json'),
                                  'model': 'gemini:gemini-3.8-flash', 'generated_at': '2026-10-08T10:00:00Z'}]
    assert client.get('/api/papers/Unknown/info').status_code == 404

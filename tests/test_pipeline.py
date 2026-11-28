import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import embedding_stage, summarization  # noqa: E402
from scripts.manifest_manager import ManifestManager  # noqa: E402
from scripts.pdf_parser import build_manifest, discover_entries, parse_pending  # noqa: E402


def write_article(tmp_path, name='sampleArticle', chunks=None, tables=None, figures=None, texts=None, extra=None):
    """Minimal parsed article on disk (chunks.json + document.json)."""
    article_dir = tmp_path / name
    (article_dir / 'extracted' / 'tables').mkdir(parents=True)
    (article_dir / 'processed').mkdir(parents=True)
    texts = texts or ['Resolved chunk text', 'Second chunk text']
    (article_dir / 'extracted' / 'chunks.json').write_text(json.dumps([{'text': t} for t in texts]), encoding='utf-8')
    chunks = chunks or [
        {'id': f'chunk-{i + 1}', 'title': title, 'pages': [i + 1], 'tables': [], 'figures': []}
        for i, title in enumerate(['Introduction', 'Methods'][: len(texts)])
    ]
    for index, chunk in enumerate(chunks):
        chunk.setdefault('text_ref', {'file': 'extracted/chunks.json', 'json_pointer': f'/{index}/text'})
    document = {
        'title': name,
        'paths': {'article_dir': str(article_dir)},
        'chunks': chunks,
        'tables': tables or [],
        'figures': figures or [],
        **(extra or {}),
    }
    document_path = article_dir / 'processed' / 'document.json'
    document_path.write_text(json.dumps(document), encoding='utf-8')
    return document_path


def test_discover_entries_from_folder(tmp_path):
    source_dir = tmp_path / 'articles'
    source_dir.mkdir()
    pdf_path = source_dir / 'agentSight.pdf'
    pdf_path.write_bytes(b'%PDF-1.4\n')

    entries = discover_entries(source_dir, source_type='folder')
    assert len(entries) == 1
    assert entries[0]['source'] == str(pdf_path)


def test_build_manifest_from_bib(tmp_path):
    bib_path = tmp_path / 'refs.bib'
    bib_path.write_text(
        """@misc{sample,\n title={Example},\n url={https://arxiv.org/abs/1234},\n publisher={arXiv},\n file={PDF:/tmp/sample.pdf:application/pdf}\n}\n""",
        encoding='utf-8',
    )
    manifest = build_manifest(bib_path, tmp_path / 'to_parse.json', source_type='bib')
    assert manifest[0]['source'] == 'https://arxiv.org/pdf/1234'


def test_process_document_builds_chunk_and_table_records(monkeypatch, tmp_path):
    document_path = write_article(
        tmp_path,
        chunks=[
            {'id': 'chunk-1', 'title': '1 Introduction', 'pages': [1, 2], 'tables': ['table-1'], 'figures': ['figure-1']},
            {'id': 'chunk-2', 'title': 'References', 'pages': [3], 'tables': [], 'figures': []},
        ],
        texts=['Resolved chunk text', '[1] A. Author. Some cited paper. 2020.'],
        tables=[{'id': 'table-1', 'captions': [], 'text': 'Table 1: Main results\n\n| A | B |\n|---|---|\n| 1 | 2 |',
                 'path': 'extracted/tables/table1.md', 'pages': [2]}],
        figures=[{'id': 'figure-1', 'captions': ['Figure 1: Architecture']}],
        extra={'metadata': {'title': 'A Sample Paper', 'year': 2025, 'authors': ['Ada Lovelace']}},
    )
    captured = []

    def fake_encode(texts, batch_size=4, model='bge-m3', ollama_url=None, progress_callback=None):
        captured.extend(texts)
        return [[1.0, 0.0] for _ in texts]

    monkeypatch.setattr(embedding_stage, 'encode_embeddings', fake_encode)
    records = embedding_stage.process_document(str(document_path), store=False, log_dir=tmp_path / 'logs', quiet=True)

    # References are not embedded; the table becomes its own record.
    assert [r['type'] for r in records] == ['chunk', 'table']
    chunk, table = records
    assert chunk['id'] == 'chunk-1' and chunk['pages'] == [1, 2]
    meta = chunk['metadata']
    assert meta['doc_id'] == 'sampleArticle'
    assert meta['paper_title'] == 'A Sample Paper'
    assert meta['year'] == 2025
    assert meta['section'] == '1 Introduction'
    assert meta['section_role'] == 'body'
    assert meta['has_tables'] is True and meta['has_figures'] is True
    assert captured[0].startswith('Paper: A Sample Paper\nSection: 1 Introduction\n\nResolved chunk text')
    assert 'Table: Table 1: Main results' in captured[1]
    assert '| 1 | 2 |' in captured[1]


def test_manifest_select_entries_matches_title_filename_and_wildcard(tmp_path):
    manager = ManifestManager(tmp_path / 'manifest.json')
    manager.add_entry('C:/papers/AgentSight.pdf', 'file', 'Agent Sight')
    manager.add_entry('C:/papers/Other.pdf', 'file', 'Other Paper')

    assert [entry.title for entry in manager.select_entries(['agentsight'])] == ['Agent Sight']
    assert [entry.title for entry in manager.select_entries(['Other.pdf'])] == ['Other Paper']
    assert [entry.title for entry in manager.select_entries(['agent*'])] == ['Agent Sight']


def test_targeted_summarize_only_does_not_require_manifest_embed_status(monkeypatch, tmp_path):
    manifest_path = tmp_path / 'manifest.json'
    manager = ManifestManager(manifest_path)
    entry = manager.add_entry('C:/papers/AEGIS_AuditLayer.pdf', 'file', 'AEGIS_AuditLayer')
    entry.mark_parse_completed('C:/output/document.json', 'hash')
    manager.save()

    calls = []

    def fake_process_document(document_path, **kwargs):
        calls.append(document_path)
        return []

    monkeypatch.setattr('scripts.pdf_parser.process_document', fake_process_document)
    parse_pending(manifest_path, output_dir=tmp_path / 'output', embed=False, summarize_only=True,
                  summary_kind='narrative', force_summary=True, article_selectors=['AEGIS_AuditLayer'], quiet=True)

    assert len(calls) == 1
    assert Path(calls[0]).parts[-3:] == ('AEGIS_AuditLayer', 'processed', 'document.json')


def test_process_document_writes_embedding_status_after_store(monkeypatch, tmp_path):
    document_path = write_article(tmp_path, name='storedArticle', texts=['Stored chunk text'])
    store_calls = []

    monkeypatch.setattr(embedding_stage, 'encode_embeddings', lambda texts, **kwargs: [[0.25, 0.75, 0.5]])
    monkeypatch.setattr(embedding_stage, 'store_in_chroma', lambda records, texts, **kwargs: store_calls.append(kwargs))

    records = embedding_stage.process_document(
        str(document_path), store=True, chroma_dir=str(tmp_path / 'chroma'), collection_name='test_chunks',
        model='bge-m3', log_dir=tmp_path / 'logs', quiet=True,
    )

    status = json.loads((document_path.parent / 'embedding_status.json').read_text(encoding='utf-8'))
    assert len(records) == 1
    assert store_calls[0]['collection_name'] == 'test_chunks'
    assert status['status'] == 'completed'
    assert status['collection'] == 'test_chunks'
    assert status['embedded_chunks'] == 1
    assert status['vector_dimension'] == 3
    assert 'phase=embedding_indexed' in (tmp_path / 'logs' / 'ingestion.log').read_text(encoding='utf-8')


class FakeResponse:
    def __init__(self, payload=None, status_code=200, text='', headers=None):
        self._payload = payload or {}
        self.status_code = status_code
        self.text = text
        self.headers = headers or {}

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(self.status_code)


def _loaded_document(tmp_path, **kwargs):
    return embedding_stage.load_document(str(write_article(tmp_path, **kwargs)))


def test_full_context_summary_validates_schema_and_resolves_artifacts(monkeypatch, tmp_path):
    monkeypatch.setenv('OPENROUTER_API_KEY', 'test-key')
    document = _loaded_document(
        tmp_path,
        chunks=[{'id': 'chunk-1', 'title': '4 Results', 'pages': [5], 'tables': ['table-1'], 'figures': []}],
        texts=['Our method reaches 91% accuracy.'],
        tables=[{'id': 'table-1', 'captions': [], 'text': 'Table 1: Accuracy\n\n| M | Acc |\n|---|---|\n| Ours | 91 |', 'pages': [5]}],
    )
    captured = {}
    answer = {
        'bibliographic': {'title': 'Demo', 'year': '2025'},
        'tldr': 'Demo paper.',
        'key_results': [{'finding': 'High accuracy', 'value': '91%', 'metric': 'accuracy', 'evidence': 'Table 1'}],
        'key_tables': [{'table_id': 'Table 1', 'takeaway': 'Ours wins'}, {'table_id': 'table-9', 'takeaway': 'bogus'}],
    }

    def fake_post(url, json=None, headers=None, timeout=None):
        captured.update(url=url, json=json, headers=headers)
        return FakeResponse({'choices': [{'message': {'content': '```json\n' + __import__('json').dumps(answer) + '\n```'}}]})

    monkeypatch.setattr(summarization.requests, 'post', fake_post)
    monkeypatch.setattr(summarization, 'SUMMARY_MIN_INTERVAL_SECONDS', 0)
    result = summarization.summarize_document_full_context(
        document, model='some/model:free', base_url='https://openrouter.ai/api/v1', summary_kind='structured_full')

    assert captured['url'] == 'https://openrouter.ai/api/v1/chat/completions'
    assert captured['headers']['Authorization'] == 'Bearer test-key'
    assert captured['json']['response_format']['type'] == 'json_schema'
    assert 'key_results' in captured['json']['response_format']['json_schema']['schema']['properties']
    prompt = captured['json']['messages'][1]['content']
    assert '[table-1]' in prompt and '| Ours | 91 |' in prompt
    structured = result['structured']
    assert structured['key_tables'] == [{'table_id': 'table-1', 'caption': 'Table 1: Accuracy', 'takeaway': 'Ours wins'}]
    assert structured['experimental_setup']['metrics'] == []  # defaults filled by the schema

    target = tmp_path / 'export'
    target.mkdir()
    markdown = summarization.render_markdown(result, document, target)
    assert '## Key results' in markdown and '| High accuracy | 91% |' in markdown
    assert '### Table 1: Accuracy' in markdown and '| Ours | 91 |' in markdown


def test_openrouter_chat_retries_then_reports_rate_limit(monkeypatch):
    monkeypatch.setenv('OPENROUTER_API_KEY', 'test-key')
    calls = []

    def fake_post(url, json=None, headers=None, timeout=None):
        calls.append(1)
        return FakeResponse(status_code=429, text='Rate limit exceeded', headers={'Retry-After': '0'})

    monkeypatch.setattr(summarization.requests, 'post', fake_post)
    monkeypatch.setattr(summarization.time, 'sleep', lambda _s: None)
    with pytest.raises(ValueError, match='rate limit'):
        summarization.openrouter_chat([{'role': 'user', 'content': 'hi'}], model='m', max_retries=2, min_interval=0)
    assert len(calls) == 3


def test_openrouter_chat_stops_on_daily_quota(monkeypatch):
    monkeypatch.setenv('OPENROUTER_API_KEY', 'test-key')
    monkeypatch.setattr(summarization.requests, 'post', lambda *a, **k: FakeResponse(
        status_code=429, text='Rate limit exceeded: free-models-per-day'))
    with pytest.raises(summarization.DailyQuotaExceeded):
        summarization.openrouter_chat([{'role': 'user', 'content': 'hi'}], model='m', min_interval=0)


def test_openrouter_chat_normalizes_content_parts(monkeypatch):
    monkeypatch.setenv('OPENROUTER_API_KEY', 'test-key')
    monkeypatch.setattr(summarization.requests, 'post', lambda *a, **k: FakeResponse(
        {'choices': [{'message': {'content': [{'type': 'text', 'text': 'Narrative summary text.'}]}}]}))
    assert summarization.openrouter_chat([{'role': 'user', 'content': 'x'}], model='m', min_interval=0) == 'Narrative summary text.'


def _fake_summary(document, **kwargs):
    return {
        'document': document['title'], 'doc_id': document['_doc_id'], 'kind': kwargs.get('summary_kind', 'brief'),
        'raw_text': 'summary output', 'structured': {}, 'model': 'test-model', 'sections_summarized': 1,
        'sections_total': 1, 'timed_out': False, 'elapsed_seconds': 1.0, 'generated_at': '2026-01-01T00:00:00Z',
    }


def test_process_document_supports_full_context_summary_architecture(monkeypatch, tmp_path):
    document_path = write_article(tmp_path, name='fullContextArticle', texts=['Doc text'])
    called = {}

    def fake_summarize(document, **kwargs):
        called['summary_architecture'] = kwargs.get('summary_architecture')
        return _fake_summary(document, **kwargs)

    monkeypatch.setattr(embedding_stage, 'summarize_document_full_context', fake_summarize)
    monkeypatch.setattr(embedding_stage, 'document_already_embedded', lambda *args, **kwargs: True)
    records = embedding_stage.process_document(
        str(document_path), store=False, summarize=True, summary_architecture='full_context',
        summary_kind='brief', log_dir=tmp_path / 'logs', quiet=True,
    )
    assert records == []
    assert called['summary_architecture'] == 'full_context'
    assert (document_path.parent / 'summaries' / 'brief.json').exists()


def test_process_document_handles_summary_storage_failure_gracefully(monkeypatch, tmp_path):
    document_path = write_article(tmp_path, name='remoteSummaryArticle', texts=['Doc text'])
    monkeypatch.setattr(embedding_stage, 'summarize_document_full_context', _fake_summary)
    monkeypatch.setattr(embedding_stage, 'document_already_embedded', lambda *args, **kwargs: True)

    def fail_store(*args, **kwargs):
        raise ConnectionError('localhost:11434 refused connection')

    monkeypatch.setattr(embedding_stage, 'store_summary_in_chroma', fail_store)
    embedding_stage.process_document(
        str(document_path), store=True, summarize=True, summary_architecture='full_context',
        summary_kind='brief', log_dir=tmp_path / 'logs', quiet=True,
    )
    status = json.loads((document_path.parent / 'summary_status.json').read_text(encoding='utf-8'))
    assert status['kinds']['brief']['status'] == 'completed'


def test_summary_status_reads_legacy_format(tmp_path):
    document_path = write_article(tmp_path, texts=['x'])
    (document_path.parent / 'summary_status.json').write_text(
        json.dumps({'status': 'completed', 'kind': 'narrative', 'timed_out': False}), encoding='utf-8')
    document = embedding_stage.load_document(str(document_path))
    assert summarization.summary_already_done(document, 'narrative')
    assert not summarization.summary_already_done(document, 'structured_full')


def test_resolve_text_uses_json_pointer(tmp_path):
    document_path = write_article(tmp_path, texts=['Pointer text'])
    article_dir = document_path.parent.parent
    ref = {'file': 'extracted/chunks.json', 'json_pointer': '/0/text'}
    assert embedding_stage.resolve_text(ref, article_dir) == 'Pointer text'


def test_load_document_is_thread_safe(tmp_path):
    """Regression: documents loaded concurrently (web UI threads) used to
    resolve chunk texts against whichever paper was loaded last."""
    import threading

    paths = [write_article(tmp_path, name=f'paper{i}', texts=[f'paper {i} chunk {j}' for j in range(i + 1)],
                           chunks=[{'id': f'chunk-{j + 1}', 'title': f'Section {j}', 'pages': [1], 'tables': [], 'figures': []}
                                   for j in range(i + 1)])
             for i in range(8)]
    errors, wrong = [], []

    def work(index, path):
        for _ in range(20):
            try:
                texts = [c['text'] for c in embedding_stage.load_document(str(path))['_chunks']]
            except Exception as exc:  # pragma: no cover - the failure being guarded against
                errors.append(exc)
                return
            if texts != [f'paper {index} chunk {j}' for j in range(index + 1)]:
                wrong.append((index, texts))

    threads = [threading.Thread(target=work, args=(i, p)) for i, p in enumerate(paths)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not errors and not wrong


def test_encode_embeddings_uses_ollama_batches_and_normalizes(monkeypatch):
    from scripts import vectorstore

    calls = []

    def fake_post(url, json, timeout):
        calls.append(json['input'])
        return FakeResponse({'embeddings': [[3.0, 4.0] for _ in json['input']]})

    monkeypatch.setattr(vectorstore, 'EMBED_PROVIDER', 'ollama')
    monkeypatch.setattr(vectorstore.requests, 'post', fake_post)
    embeddings = vectorstore.encode_embeddings(['one', 'two', 'three'], batch_size=2, model='bge-m3',
                                               ollama_url='http://localhost:11434/api/embed')
    assert calls == [['one', 'two'], ['three']]
    assert embeddings == [[0.6, 0.8], [0.6, 0.8], [0.6, 0.8]]


def test_openrouter_chat_downgrades_rejected_features(monkeypatch):
    monkeypatch.setenv('OPENROUTER_API_KEY', 'test-key')
    seen = []

    def fake_post(url, json=None, headers=None, timeout=None):
        seen.append({k: json.get(k) for k in ('reasoning', 'response_format')})
        if len(seen) < 4:
            return FakeResponse(status_code=400, text='unsupported parameter')
        return FakeResponse({'choices': [{'message': {'content': '{}'}}]})

    monkeypatch.setattr(summarization.requests, 'post', fake_post)
    summarization.openrouter_chat([{'role': 'user', 'content': 'x'}], model='m', min_interval=0,
                                  json_schema={'type': 'object'}, reasoning_effort='low')
    assert seen[0]['reasoning'] == {'effort': 'low'} and seen[0]['response_format']['type'] == 'json_schema'
    assert seen[1]['reasoning'] is None and seen[1]['response_format']['type'] == 'json_schema'
    assert seen[2]['response_format'] == {'type': 'json_object'}
    assert seen[3]['response_format'] is None

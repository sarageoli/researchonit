"""``kb``: one command line for the whole project.

    kb serve                         # web UI + API on http://127.0.0.1:8000
    kb ingest --summarize            # same flags as `python -m scripts.pdf_parser`
    kb ask --query "..."             # RAG assistant (scripts/rag.py)
    kb facets | kb reindex | kb query | kb code-availability | kb eval-retrieval
    kb db status | check --fix | backup | restore | import-legacy | export | ...   # database maintenance
    kb papers / kb jobs              # remove papers; run many papers at once

Most subcommands forward their arguments unchanged to the existing script,
so `kb ingest --help` prints that script's own help.
"""

from __future__ import annotations

import importlib
import json
import os
import sys
from pathlib import Path
from typing import List, Optional

import typer

# Output redirected to a file or pipe gets the Windows code page (cp1252),
# which cannot encode the pipeline's progress symbols (✓ → ⚠): write UTF-8.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, 'reconfigure') and not _stream.isatty():
        _stream.reconfigure(encoding='utf-8', errors='replace')

app = typer.Typer(help='ResearchOnIt: ingest papers, ask questions, run the web UI.',
                  no_args_is_help=True, add_completion=False)

_PASSTHROUGH = {'allow_extra_args': True, 'ignore_unknown_options': True, 'help_option_names': []}


def _forward(module: str, prog: str, args: List[str]) -> None:
    """Run ``module.main()`` as if it had been called with ``args``."""
    saved = sys.argv
    sys.argv = [prog, *args]
    try:
        importlib.import_module(module).main()
    finally:
        sys.argv = saved


def _passthrough(name: str, module: str, help_text: str) -> None:
    @app.command(name, context_settings=_PASSTHROUGH, help=help_text, add_help_option=False)
    def command(ctx: typer.Context) -> None:
        _forward(module, f'kb {name}', ctx.args)


_passthrough('ingest', 'scripts.pdf_parser', 'Parse, embed and summarize PDFs (flags of scripts/pdf_parser.py).')
_passthrough('ask', 'scripts.rag', 'Ask questions on the command line (flags of scripts/rag.py).')
_passthrough('facets', 'scripts.facets', 'Extract the corpus inventory facets (flags of scripts/facets.py).')
_passthrough('reindex', 'scripts.reindex', 'Rebuild the vector index from parsed output, no Docling.')
_passthrough('query', 'scripts.query_vector_db', 'Inspect retrieval for a query.')
_passthrough('code-availability', 'scripts.code_availability', 'Check or fill code availability in summaries.')
_passthrough('eval-retrieval', 'scripts.eval_retrieval', 'hit@k / MRR on tests/retrieval_eval.json.')


@app.command()
def serve(
    host: Optional[str] = typer.Option(None, help='Default: WEB_UI_HOST (127.0.0.1, this machine only).'),
    port: Optional[int] = typer.Option(None, help='Default: WEB_UI_PORT (8000).'),
    reload: bool = typer.Option(False, help='Restart on code changes (development).'),
) -> None:
    """Start the web UI and REST API."""
    import uvicorn

    from kb.config import get_settings

    settings = get_settings()
    host = host or settings.web_ui_host
    # In Docker (KB_IN_CONTAINER) the server must listen on 0.0.0.0; compose.yaml
    # publishes the port on 127.0.0.1 only, so the warning does not apply there.
    in_container = os.getenv('KB_IN_CONTAINER') == '1'
    if host not in ('127.0.0.1', 'localhost', '::1') and not settings.web_ui_token and not in_container:
        typer.secho(f'Warning: serving on {host} without WEB_UI_TOKEN; anyone on the network can use the API.',
                    fg=typer.colors.YELLOW, err=True)
    uvicorn.run('kb.api.app:create_app', factory=True, host=host, port=port or settings.web_ui_port,
                reload=reload, log_level='info')


# ----------------------------------------------------------------------
# kb jobs: the scheduler from the command line
# ----------------------------------------------------------------------

jobs_app = typer.Typer(help='Ingestion jobs: add papers or redo stages on many papers, in parallel.',
                       no_args_is_help=True)
app.add_typer(jobs_app, name='jobs')


def _server_url() -> Optional[str]:
    """The running web server, if any: jobs are then sent to it, so one
    process writes the index."""
    import requests

    from kb.config import get_settings

    settings = get_settings()
    host = '127.0.0.1' if settings.web_ui_host in ('0.0.0.0', '::') else settings.web_ui_host
    url = f'http://{host}:{settings.web_ui_port}'
    try:
        requests.get(f'{url}/health', timeout=1,
                     headers={'Authorization': f'Bearer {settings.web_ui_token}'} if settings.web_ui_token else {})
        return url
    except requests.RequestException:
        return None


def _options(actions: List[str], summary_kind: List[str], summary_model: str, facets_model: str,
             facets: bool, embed: bool, ocr: bool) -> dict:
    return {'actions': actions, 'summary_kinds': summary_kind, 'summary_model': summary_model,
            'facets_model': facets_model, 'facets': facets, 'embed': embed, 'ocr': ocr}


def _follow(scheduler, ids: List[str]) -> int:
    """Print progress until the jobs finish; exit code 1 if any failed."""
    import time

    last: dict = {}
    while True:
        jobs = [scheduler.get(i) for i in ids]
        for job in jobs:
            state = (job['status'], job['stage'], job['waiting'])
            if last.get(job['id']) != state:
                last[job['id']] = state
                detail = job['waiting'] or job['stage'] or job['error']
                typer.echo(f"{job['name'] or job['source']:<40} {job['status']:<9} {detail}")
        if all(j['status'] in ('done', 'error', 'cancelled') for j in jobs):
            return int(any(j['status'] != 'done' for j in jobs))
        time.sleep(1)


def _run(submit, describe: str, workers_note: bool = True) -> None:
    """Headless scheduler in this process (no web server running)."""
    from kb.scheduler import Scheduler

    scheduler = Scheduler(persist=False).start(recover=False)
    resources = scheduler.resources.resources
    if workers_note:
        typer.echo(f'{describe}: parse x{resources.parse}, remote LLM x{resources.remote_llm}, '
                   f'local LLM x{resources.local_llm}, GPU x{resources.gpu} '
                   f'({resources.ram_available_gb} GB RAM free, {resources.cpus} CPUs)')
    jobs = submit(scheduler)
    code = _follow(scheduler, [j.id for j in jobs])
    scheduler.stop()
    raise typer.Exit(code)


@jobs_app.command('add')
def jobs_add(
    sources: List[str] = typer.Argument(..., help='PDF files or paper URLs'),
    summary_kind: List[str] = typer.Option([], '--summary-kind', help='Summary kinds to generate (repeatable)'),
    summary_model: str = typer.Option('', help='Model for summaries (catalog alias or ref)'),
    facets_model: str = typer.Option('', help='Model for the inventory'),
    facets: bool = typer.Option(True, help='Extract the inventory'),
    embed: bool = typer.Option(True, help='Embed (needed for search and summaries)'),
    ocr: bool = typer.Option(False, help='OCR for scanned PDFs'),
) -> None:
    """Add papers (files or URLs) to the library."""
    import requests

    from scripts.ingest_jobs import IngestOptions

    options = _options([], summary_kind, summary_model, facets_model, facets, embed, ocr)
    files = [Path(s) for s in sources if not s.startswith(('http://', 'https://'))]
    urls = [s for s in sources if s.startswith(('http://', 'https://'))]
    missing = [str(f) for f in files if not f.is_file()]
    if missing:
        raise typer.BadParameter(f'Not found: {missing}')
    server = _server_url()
    if server:
        jobs = []
        if urls:
            jobs += requests.post(f'{server}/api/ingest', json={'urls': urls, 'options': options}).json().get('jobs', [])
        for file in files:
            with open(file, 'rb') as handle:
                jobs += requests.post(f'{server}/api/ingest', files={'files': (file.name, handle)},
                                      data={'options': json.dumps(options)}).json().get('jobs', [])
        typer.echo(f'Sent {len(jobs)} job(s) to the running server ({server}); follow them in the web UI.')
        return

    def submit(scheduler):
        parsed = IngestOptions.from_dict(options)
        return [scheduler.submit_url(u, parsed) for u in urls] + \
            [scheduler.submit_upload(f.read_bytes(), f.name, parsed) for f in files]

    _run(submit, f'Adding {len(sources)} paper(s)')


@jobs_app.command('run')
def jobs_run(
    papers: List[str] = typer.Argument(..., help='doc_ids, titles or globs (e.g. "memory*"); "all" for every paper'),
    action: List[str] = typer.Option(..., '--action', help='parse | embed | summarize | facets (repeatable)'),
    summary_kind: List[str] = typer.Option([], '--summary-kind', help='Summary kinds (with --action summarize)'),
    summary_model: str = typer.Option('', help='Model for summaries'),
    facets_model: str = typer.Option('', help='Model for the inventory'),
) -> None:
    """Redo stages on papers already in the library, in parallel."""
    import fnmatch

    import requests

    from scripts.ingest_jobs import IngestOptions
    from scripts.retrieval import get_retriever

    options = _options(action, summary_kind, summary_model, facets_model, True, True, False)
    IngestOptions.from_dict(options)  # validates the actions
    listed = get_retriever().list_papers()
    wanted = [p.casefold() for p in papers]
    doc_ids = [p['doc_id'] for p in listed if 'all' in wanted or any(
        fnmatch.fnmatch(p['doc_id'].casefold(), w) or w in str(p['title']).casefold() for w in wanted)]
    if not doc_ids:
        raise typer.BadParameter(f'No paper matches {papers}')
    server = _server_url()
    if server:
        response = requests.post(f'{server}/api/jobs', json={'doc_ids': doc_ids, 'options': options})
        if response.status_code >= 400:
            raise typer.BadParameter(response.json().get('error', response.text))
        typer.echo(f'Sent {len(doc_ids)} job(s) to the running server ({server}); follow them in the web UI.')
        return

    def submit(scheduler):
        retriever = get_retriever()
        return [scheduler.submit_paper(d, IngestOptions.from_dict(options), retriever.paper_meta(d).get('pdf_path') or '')
                for d in doc_ids]

    _run(submit, f'{", ".join(action)} on {len(doc_ids)} paper(s)')


@jobs_app.command('list')
def jobs_list(limit: int = typer.Option(20, help='How many recent jobs')) -> None:
    """Recent jobs of the web server (from the catalog)."""
    from datetime import datetime

    from kb.catalog import get_catalog

    for job in reversed(get_catalog().load_jobs(limit)):
        when = datetime.fromtimestamp(job.get('created_at') or 0).strftime('%Y-%m-%d %H:%M')
        typer.echo(f"{when}  {job['status']:<9} {(job.get('name') or job.get('source'))[:40]:<40} "
                   f"{','.join(job.get('done_stages') or [])}  {job.get('error') or job.get('waiting') or ''}")


@jobs_app.command('resources')
def jobs_resources() -> None:
    """The pool sizes this machine gets (and how to override them)."""
    from kb.resources import detect

    for key, value in detect().to_dict().items():
        typer.echo(f'{key:<18} {value}')
    typer.echo('\nOverride with INGEST_PARSE_WORKERS, INGEST_REMOTE_LLM_WORKERS, INGEST_LOCAL_LLM_WORKERS, '
               'INGEST_GPU_WORKERS, INGEST_MAX_ACTIVE_JOBS, INGEST_MIN_FREE_MB in .env.')


# ----------------------------------------------------------------------
# kb papers: list, inspect and remove papers
# ----------------------------------------------------------------------

papers_app = typer.Typer(help='Papers in the library: list, show, remove (trash), restore, delete permanently.',
                         no_args_is_help=True)
app.add_typer(papers_app, name='papers')


def _match_papers(selectors: List[str]) -> List[str]:
    import fnmatch

    from kb.dbtools import parsed_papers
    from scripts.retrieval import get_retriever

    wanted = [s.casefold() for s in selectors]
    # Parsed papers too: one whose embedding never finished is not searchable but can still be removed.
    known = dict.fromkeys([p['doc_id'] for p in get_retriever().list_papers()] + list(parsed_papers()))
    return [doc_id for doc_id in known
            if any(fnmatch.fnmatch(doc_id.casefold(), w) or doc_id.casefold() == w for w in wanted)]


def _size(n: int) -> str:
    return f'{n / 2**20:.1f} MB' if n >= 2**20 else f'{n / 2**10:.0f} KB'


def _print_plan(plan: dict) -> None:
    records = ', '.join(f'{n} in {c}' for c, n in plan['records'].items()) or 'none'
    typer.echo(f"{plan['doc_id']}  ({plan['title']})")
    typer.echo(f"  vector records   {records}")
    typer.echo(f"  keyword index    {plan['keyword_records']} records")
    typer.echo(f"  output folder    {plan['article_dir'] or '-'} ({_size(plan['article_bytes'])})")
    if plan['pdf_path']:
        where = 'moved to the trash' if plan['pdf_moved'] else 'kept (outside bib/articles)'
        typer.echo(f"  PDF              {plan['pdf_path']} ({_size(plan['pdf_bytes'])}, {where})")
    typer.echo(f"  manifest entries {len(plan['manifest_sources'])}")
    if plan['mention_names']:
        typer.echo(f"  inventory        drops mentions of {', '.join(plan['mention_names'][:8])}"
                   f"{' …' if len(plan['mention_names']) > 8 else ''} in other papers")
    if plan['active_jobs']:
        typer.echo(f"  jobs             {len(plan['active_jobs'])} queued job(s) cancelled")
    if plan['conversations']:
        typer.echo(f"  conversations    {plan['conversations']} cite it (kept; the citation shows it was removed)")
    for note in plan['notes']:
        typer.echo(f'  your note        {note} (kept)')


def _api(method: str, path: str, **kwargs):
    import requests

    server = _server_url()
    if not server:
        return None
    response = requests.request(method, f'{server}{path}', timeout=600, **kwargs)
    data = response.json()
    if response.status_code >= 400:
        raise typer.BadParameter(data.get('error', response.text))
    return data


@papers_app.command('list')
def papers_list(trashed: bool = typer.Option(False, '--trashed', help='Papers in the trash'),
                match: str = typer.Option('', help='Filter on title or id')) -> None:
    """Papers in the library (or in the trash)."""
    if trashed:
        from kb.library import list_trash

        for item in list_trash():
            typer.echo(f"{item['trashed_at'] or '':<22} {item['doc_id']:<40} {_size(item['bytes'])}")
        return
    from scripts.retrieval import get_retriever

    for paper in get_retriever().list_papers():
        line = f"{paper['doc_id']:<40} {paper.get('year') or '':<5} {paper['title']}"
        if match.casefold() in line.casefold():
            typer.echo(line[:150])


@papers_app.command('show')
def papers_show(doc_id: str) -> None:
    """Everything that belongs to a paper (records, files, notes)."""
    from kb.library import LibraryError, removal_plan

    try:
        _print_plan(removal_plan(doc_id).to_dict())
    except LibraryError as exc:
        raise typer.BadParameter(str(exc)) from exc


@papers_app.command('rm')
def papers_rm(
    selectors: List[str] = typer.Argument(..., help='doc_ids or globs (e.g. "skill*")'),
    dry_run: bool = typer.Option(False, '--dry-run', help='Only show what would be removed'),
    purge: bool = typer.Option(False, '--purge', help='Delete permanently instead of moving to the trash'),
    keep_pdf: bool = typer.Option(False, '--keep-pdf', help='Leave the PDF in bib/articles'),
    yes: bool = typer.Option(False, '-y', '--yes', help='Do not ask for confirmation'),
) -> None:
    """Remove papers: to the trash (restorable), or permanently with --purge."""
    from kb import library

    doc_ids = _match_papers(selectors)
    if not doc_ids:
        raise typer.BadParameter(f'No paper matches {selectors}')
    for doc_id in doc_ids:
        _print_plan(library.removal_plan(doc_id).to_dict())
    if dry_run:
        return
    action = 'DELETE PERMANENTLY' if purge else 'move to the trash'
    if not yes and not typer.confirm(f'{action}: {len(doc_ids)} paper(s)?'):
        raise typer.Exit(1)
    if _api('POST', '/api/papers/batch-delete', json={'doc_ids': doc_ids, 'purge': purge, 'keep_pdf': keep_pdf}) \
            is not None:
        typer.echo(f'Done by the running server ({len(doc_ids)} paper(s)).')
        return
    for doc_id in doc_ids:
        library.trash(doc_id, keep_pdf=keep_pdf)
        if purge:
            library.purge(doc_id)
        typer.echo(f"{doc_id}: {'deleted' if purge else 'moved to the trash (kb papers restore ' + doc_id + ')'}")


@papers_app.command('restore')
def papers_restore(doc_ids: List[str]) -> None:
    """Bring papers back from the trash."""
    from kb import library

    for doc_id in doc_ids:
        if _api('POST', f'/api/papers/{doc_id}/restore') is None:
            library.restore(doc_id)
        typer.echo(f'{doc_id}: restored')


@papers_app.command('purge')
def papers_purge(
    doc_ids: List[str] = typer.Argument(None, help='Trashed papers (default: see --older-than)'),
    older_than: Optional[float] = typer.Option(None, help='Papers trashed more than this many days ago'),
    yes: bool = typer.Option(False, '-y', '--yes'),
) -> None:
    """Delete trashed papers permanently."""
    from kb import library

    if not doc_ids and older_than is None:
        raise typer.BadParameter('Name papers or pass --older-than DAYS (0 empties the trash).')
    targets = doc_ids or [p['doc_id'] for p in library.list_trash()]
    if not yes and not typer.confirm(f'Permanently delete {"these" if doc_ids else "trashed"} papers '
                                     f'({len(targets)} in the trash)?'):
        raise typer.Exit(1)
    if doc_ids:
        for doc_id in doc_ids:
            if _api('DELETE', f'/api/trash/{doc_id}') is None:
                library.purge(doc_id)
            typer.echo(f'{doc_id}: deleted')
        return
    result = _api('POST', '/api/trash/purge', params={'older_than_days': older_than})
    purged = result['purged'] if result is not None else library.purge_older_than(older_than)
    typer.echo(f'Deleted {len(purged)} paper(s): {", ".join(purged)}' if purged else 'Nothing to delete.')


# ----------------------------------------------------------------------
# kb db: database maintenance
# ----------------------------------------------------------------------

db_app = typer.Typer(help='Database maintenance: status, check/repair, backup/restore, import, export.',
                     no_args_is_help=True)
app.add_typer(db_app, name='db')


def _require_stopped_server(what: str) -> None:
    if _server_url():
        typer.secho(f'The web server is running. Stop it before you {what} (it uses the same stores).',
                    fg=typer.colors.RED, err=True)
        raise typer.Exit(2)


def _mb(n: int) -> str:
    return f'{n / 2**20:,.1f} MB'


@db_app.command('status')
def db_status(as_json: bool = typer.Option(False, '--json')) -> None:
    """Papers, stages, collections, index sizes, disk usage, last backup."""
    from kb import dbtools

    info = dbtools.status()
    if as_json:
        typer.echo(json.dumps(info, indent=1))
        return
    c = info['catalog']
    typer.echo(f"Catalog        {c['path']} (schema v{c['schema']}, {_mb(c['bytes'])})")
    typer.echo(f"Sources        {c['sources']}: parsed {c['parsed']}, embedded {c['embedded']}, "
               f"summarized {c['summarized']}; trashed {c['trashed']}; jobs {c['jobs']}")
    typer.echo(f"Papers on disk {info['papers_on_disk']}")
    typer.echo(f"Embedding      {info['embedding']}")
    for col in info['collections']:
        flag = ' (active)' if col['active'] else ''
        typer.echo(f"  {col['name']:<26} {col['records']:>7} records, keyword {col['keyword_records']:>7}  "
                   f"{col['embedding']}{flag}")
    d = info['disk']
    typer.echo(f"Disk           chroma {_mb(d['chroma'])}, keyword {_mb(info['keyword_index']['bytes'])}, "
               f"output {_mb(d['output'])}, PDFs {_mb(d['pdfs'])}, trash {_mb(d['trash'])}")
    typer.echo(f"Last backup    {info['last_backup'] or 'never (kb db backup)'}")


@db_app.command('check')
def db_check(fix: bool = typer.Option(False, '--fix', help='Apply the safe repairs'),
             as_json: bool = typer.Option(False, '--json')) -> None:
    """Consistency of catalog, Chroma, keyword index and files (exit 1 if issues remain)."""
    from kb import dbtools

    if fix:
        _require_stopped_server('repair the database')
    issues = dbtools.check(fix=fix)
    if as_json:
        typer.echo(json.dumps([i.to_dict() for i in issues], indent=1))
    else:
        if not issues:
            typer.secho('No issues found.', fg=typer.colors.GREEN)
        for issue in issues:
            mark = 'fixed  ' if issue.fixed else ('fixable' if issue.fixable else 'found  ')
            typer.echo(f"[{mark}] {issue.kind:<22} {issue.message}")
            if issue.doc_ids and not issue.fixed:
                more = ' ...' if len(issue.doc_ids) > 10 else ''
                typer.echo(f"          {', '.join(issue.doc_ids[:10])}{more}")
        if any(i.fixable and not i.fixed for i in issues):
            typer.echo('Run `kb db check --fix` to apply the safe repairs.')
    raise typer.Exit(int(any(not i.fixed for i in issues)))


@db_app.command('backup')
def db_backup(to: Optional[Path] = typer.Option(None, help='Zip file (default DATA_DIR/backups/)'),
              with_output: bool = typer.Option(False, help='Also the parsed papers (output/)')) -> None:
    """Consistent snapshot of catalog, Chroma, keyword index, config and chats."""
    from kb import dbtools

    server = _api('POST', '/api/jobs/hold', params={'reason': 'paused while a backup is taken'})
    try:
        path = dbtools.backup(to, with_output=with_output)
    finally:
        if server is not None:
            _api('POST', '/api/jobs/release')
    typer.echo(f'Backup written: {path} ({_mb(path.stat().st_size)})')


@db_app.command('restore')
def db_restore(archive: Path, yes: bool = typer.Option(False, '-y', '--yes')) -> None:
    """Replace the stores with a backup (the current ones are kept aside)."""
    from kb import dbtools

    _require_stopped_server('restore a backup')
    if not yes and not typer.confirm(f'Replace the catalog, Chroma and keyword index with {archive.name}?'):
        raise typer.Exit(1)
    aside = dbtools.restore(archive)
    typer.echo(f'Restored. The previous stores are in {aside}.')


@db_app.command('migrate')
def db_migrate() -> None:
    """Apply schema migrations of the catalog and the keyword index."""
    from kb.catalog import MIGRATIONS, get_catalog
    from scripts.keyword_index import MIGRATIONS as INDEX_MIGRATIONS, get_index

    catalog, index = get_catalog(), get_index()
    version = index._db.execute('PRAGMA user_version').fetchone()[0]
    typer.echo(f'catalog        v{catalog.version} of {len(MIGRATIONS)}')
    typer.echo(f'keyword index  v{version} of {len(INDEX_MIGRATIONS)}')


@db_app.command('import-legacy')
def db_import_legacy(
    source: Path = typer.Option(..., '--from', help='The other checkout, e.g. ../old-checkout'),
    update: bool = typer.Option(False, help='Also overwrite papers that exist here'),
    dry_run: bool = typer.Option(False, '--dry-run', help='Only count what would be imported'),
    papers: List[str] = typer.Option([], '--paper', help='Only these doc_ids (repeatable)'),
) -> None:
    """Copy papers from another checkout: outputs, PDFs, manifest, metadata,
    chats and their vector records (no re-embedding). The source is only read."""
    from kb import dbtools

    if not dry_run:
        _require_stopped_server('import papers')
    report = dbtools.import_legacy(source, update=update, dry_run=dry_run, log=typer.echo, papers=papers or None)
    typer.echo(('Would import: ' if dry_run else 'Imported: ') + ', '.join(f'{v} {k}' for k, v in report.items()))


@db_app.command('export')
def db_export(fmt: str = typer.Option('json', '--format', help='json | csv | bibtex'),
              out: Optional[Path] = typer.Option(None, help='File (default: print)'),
              papers: List[str] = typer.Option([], '--paper', help='Only these doc_ids (repeatable)')) -> None:
    """Papers with their metadata and stages."""
    from kb import dbtools

    text = dbtools.export(dbtools.paper_records(papers or None), fmt)
    if out:
        out.write_text(text, encoding='utf-8')
        typer.echo(f'Wrote {out}')
    else:
        typer.echo(text)


@db_app.command('vacuum')
def db_vacuum() -> None:
    """Compact the catalog and the keyword index."""
    from kb import dbtools

    _require_stopped_server('compact the databases')
    for name, saved in dbtools.vacuum().items():
        typer.echo(f'{name:<14} {saved / 2**20:,.1f} MB freed')


@db_app.command('inspect')
def db_inspect(doc_id: str, limit: int = typer.Option(20, help='Records shown per collection')) -> None:
    """The records of one paper in every collection."""
    from kb import dbtools

    info = dbtools.inspect(doc_id, limit)
    if not info['collections']:
        raise typer.BadParameter(f'No records for {doc_id}')
    for name, data in info['collections'].items():
        typer.echo(f"{name}: {data['records']} records  {data['metadata']}")
        for record in data['sample']:
            typer.echo(f"  {record['id']:<40} {record['type'] or '':<8} {record['chars']:>6} chars  "
                       f"p.{record['pages']}  {record['section'][:60]}")


@db_app.command('collections')
def db_collections() -> None:
    """Chroma collections with their records and embedding model."""
    from kb import dbtools

    for col in dbtools.status()['collections']:
        active = '  (active)' if col['active'] else ''
        typer.echo(f"{col['name']:<28} {col['records']:>8} records  {col['embedding']}{active}")


@db_app.command('drop')
def db_drop(name: str, force: bool = typer.Option(False, help='Allow dropping the active collection'),
            yes: bool = typer.Option(False, '-y', '--yes')) -> None:
    """Delete a Chroma collection (and its keyword index rows)."""
    from kb import dbtools

    _require_stopped_server('drop a collection')
    if not yes and not typer.confirm(f'Delete collection {name} and all its records?'):
        raise typer.Exit(1)
    try:
        typer.echo(f'Dropped {name} ({dbtools.drop_collection(name, force)} records).')
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc


@db_app.command('rename')
def db_rename(old: str, new: str) -> None:
    """Rename a Chroma collection (update DEFAULT_COLLECTION accordingly)."""
    from kb import dbtools

    _require_stopped_server('rename a collection')
    dbtools.rename_collection(old, new)
    typer.echo(f'Renamed {old} -> {new}.')


@db_app.command('reindex', context_settings=_PASSTHROUGH, add_help_option=False)
def db_reindex(ctx: typer.Context) -> None:
    """Rebuild the index from parsed papers (flags of scripts/reindex.py);
    --fts-only / --fts-rebuild only reconcile / rebuild the keyword index."""
    args = list(ctx.args)
    if '--fts-only' in args or '--fts-rebuild' in args:
        mode = '--rebuild' if '--fts-rebuild' in args else '--sync'
        rest = [a for a in args if a not in ('--fts-only', '--fts-rebuild')]
        _forward('scripts.keyword_index', 'kb db reindex', [mode, *rest])
        return
    _require_stopped_server('re-index')
    _forward('scripts.reindex', 'kb db reindex', args)


@db_app.command('query', context_settings=_PASSTHROUGH, add_help_option=False)
def db_query(ctx: typer.Context) -> None:
    """Retrieval debugging without an LLM (flags of scripts/query_vector_db.py)."""
    _forward('scripts.query_vector_db', 'kb db query', list(ctx.args))


if __name__ == '__main__':
    app()

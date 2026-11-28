"""Add papers by URL or upload; each becomes a job of the scheduler (kb/scheduler.py)."""

from __future__ import annotations

import json
import re
from typing import Any

from fastapi import APIRouter, Request
from fastapi.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile

from kb.api import services
from kb.api.services import ApiError
from kb.config import get_settings
from scripts import ingest_jobs, model_catalog
from scripts.facets import ingest_enabled as facets_ingest_enabled
from scripts.summarization import (
    DEFAULT_SUMMARY_ARCHITECTURE,
    DEFAULT_SUMMARY_KIND,
    SUMMARIZATION_MODEL_NAME,
    available_summary_kinds,
)

router = APIRouter(tags=['ingest'])
SUMMARY_ARCHITECTURES = ('full_context', 'map_reduce')


def parse_options(raw: Any) -> ingest_jobs.IngestOptions:
    """Validated job options (shared with /api/jobs)."""
    if isinstance(raw, str):
        try:
            raw = json.loads(raw or '{}')
        except ValueError as exc:
            raise ApiError(f'options must be JSON: {exc}') from exc
    try:
        options = ingest_jobs.IngestOptions.from_dict(raw if isinstance(raw, dict) else {})
    except ingest_jobs.IngestError as exc:
        raise ApiError(str(exc)) from exc
    unknown = [k for k in options.summary_kinds if k not in available_summary_kinds()]
    if unknown:
        raise ApiError(f'Unknown summary kind(s) {unknown}; expected {available_summary_kinds()}')
    if options.summary_kinds and not options.embed:
        raise ApiError('Summaries need the embedding stage; enable embed or drop the summaries.')
    if options.summary_architecture and options.summary_architecture not in SUMMARY_ARCHITECTURES:
        raise ApiError(f'summary_architecture must be one of {list(SUMMARY_ARCHITECTURES)}')
    for attribute in ('summary_model', 'facets_model'):
        if getattr(options, attribute):
            option = model_catalog.find(getattr(options, attribute))
            if option is None or 'summary' not in option.tasks:
                raise ApiError(f'Unknown model {getattr(options, attribute)!r}; see /api/ingest/options.')
            setattr(options, attribute, option.ref)
    return options


@router.get('/api/ingest/options')
def ingest_options():
    """Choices for the Add papers form, with the CLI defaults."""
    return {'status': 'success', 'summary_kinds': available_summary_kinds(),
            'default_summary_kind': DEFAULT_SUMMARY_KIND,
            'summary_models': model_catalog.describe('summary', check_remote=False),
            'default_summary_model': SUMMARIZATION_MODEL_NAME,
            'summary_architectures': list(SUMMARY_ARCHITECTURES),
            'default_summary_architecture': DEFAULT_SUMMARY_ARCHITECTURE,
            'facets_default': facets_ingest_enabled(),
            'source_dir': str(ingest_jobs.DEFAULT_SOURCE_DIR)}


@router.post('/api/ingest', status_code=202)
async def ingest_submit(request: Request):
    """JSON {"urls": [...], "name"?, "options"} or multipart files[] + an
    "options" JSON field. Jobs run in parallel within the resource pools; follow
    them with /api/jobs/events or poll /api/ingest/jobs."""
    queue = services.scheduler
    limit = get_settings().max_upload_mb * 1024 * 1024
    if int(request.headers.get('content-length') or 0) > limit:
        raise ApiError(f'Upload larger than {get_settings().max_upload_mb} MB.', 413)
    try:
        if request.headers.get('content-type', '').startswith('multipart/form-data'):
            form = await request.form()
            options = parse_options(form.get('options') or '{}')
            uploads = [u for u in form.getlist('files') if isinstance(u, UploadFile)] or \
                [u for u in form.values() if isinstance(u, UploadFile)]
            if not uploads:
                raise ApiError('Give at least one URL or PDF file.')
            if any(not (u.filename or '').lower().endswith('.pdf') for u in uploads):
                raise ApiError('Only PDF files can be added.')
            jobs = []
            for upload in uploads:
                data = await upload.read()
                jobs.append(await run_in_threadpool(queue.submit_upload, data, upload.filename or 'document.pdf',
                                                    options))
        else:
            try:
                data = await request.json()
            except ValueError:
                data = {}
            data = data if isinstance(data, dict) else {}
            options = parse_options(data.get('options'))
            urls = data.get('urls') or ([data['url']] if data.get('url') else [])
            urls = [str(u).strip() for u in urls if str(u).strip()]
            if not urls:
                raise ApiError('Give at least one URL or PDF file.')
            bad = [u for u in urls if not re.match(r'^https?://[^\s/]+', u)]
            if bad:
                raise ApiError(f'Not a web address: {bad[0]}')
            name = (data.get('name') or '').strip() if len(urls) == 1 else ''
            jobs = [queue.submit_url(u, options, name) for u in urls]
    except ingest_jobs.IngestError as exc:
        raise ApiError(str(exc)) from exc
    return {'status': 'success', 'jobs': [j.to_dict() for j in jobs]}


@router.get('/api/ingest/jobs')
def ingest_job_list():
    return {'status': 'success', 'jobs': services.scheduler.list()}


@router.get('/api/ingest/jobs/{job_id}')
def ingest_job(job_id: str):
    job = services.scheduler.get(job_id)
    if job is None:
        raise ApiError(f'Unknown job {job_id}', 404)
    return {'status': 'success', 'job': job}


@router.delete('/api/ingest/jobs/{job_id}')
def ingest_job_cancel(job_id: str):
    if not services.scheduler.cancel(job_id):
        raise ApiError('No running or queued job with this id', 404)
    return {'status': 'success'}

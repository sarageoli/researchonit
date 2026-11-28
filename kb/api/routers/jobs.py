"""Ingestion jobs: list, follow live, cancel, retry; batch actions on papers
already in the library (re-parse, re-embed, summarize, re-extract inventory)."""

from __future__ import annotations

import asyncio
import json
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from kb.api import services
from kb.api.routers.ingest import parse_options
from kb.api.services import ApiError
from scripts.ingest_jobs import IngestError

router = APIRouter(tags=['jobs'])


class PaperJobsRequest(BaseModel):
    doc_ids: List[str] = Field(default_factory=list, description='Papers in the library')
    options: Dict[str, Any] = Field(default_factory=dict,
                                    description='actions (parse | embed | summarize | facets), summary_kinds, '
                                                'summary_model, facets_model, ...')


@router.get('/api/jobs')
def job_list(status: Optional[str] = None, limit: Optional[int] = None):
    """Jobs newest first, with counts per status, pool usage and the machine resources."""
    return {'status': 'success', 'jobs': services.scheduler.list(status, limit), **services.scheduler.snapshot()}


@router.get('/api/jobs/history')
def job_history(group: str = 'all', q: str = '', status: str = '', offset: int = 0, limit: int = 50):
    """A page of the job history (``group`` = active | finished | all, ``q``
    searches paper name / source / doc id), with ``total`` and per-group counts."""
    return {'status': 'success', **services.scheduler.history(group, q, status, offset, limit)}


@router.post('/api/jobs', status_code=202)
def job_submit(body: PaperJobsRequest):
    """One job per paper, e.g. {"doc_ids": [...], "options": {"actions": ["summarize"],
    "summary_kinds": ["brief"]}} or {"actions": ["facets"]} to re-extract the inventory."""
    if not body.doc_ids:
        raise ApiError('Give at least one doc_id.')
    options = parse_options(body.options)
    if not options.actions:
        raise ApiError('options.actions must name the stages to run: parse, embed, summarize, facets.')
    retriever = services.retriever_for()
    unknown = [d for d in body.doc_ids if not retriever.paper_meta(d)]
    if unknown:
        raise ApiError(f'Unknown paper(s): {unknown}', 404)
    try:
        jobs = [services.scheduler.submit_paper(doc_id, options,
                                                retriever.paper_meta(doc_id).get('pdf_path') or '')
                for doc_id in body.doc_ids]
    except IngestError as exc:
        raise ApiError(str(exc)) from exc
    return {'status': 'success', 'jobs': [job.to_dict() for job in jobs]}


async def event_stream(request: Request, interval: float = 0.5):
    """``jobs`` events (list + pools) whenever something changes, and a
    comment every 15 s to keep the connection open, until the client leaves."""
    seen, idle = -1, 0.0
    while not await request.is_disconnected():
        version = services.scheduler.version
        if version != seen:
            seen, idle = version, 0.0
            payload = {'jobs': services.scheduler.list(limit=100), **services.scheduler.snapshot()}
            yield f'event: jobs\ndata: {json.dumps(payload)}\n\n'
        elif idle >= 15:
            idle = 0.0
            yield ': keep-alive\n\n'
        await asyncio.sleep(interval)
        idle += interval


@router.get('/api/jobs/events')
async def job_events(request: Request):
    """Server-sent events with the job list; the Add papers page listens to it."""
    return StreamingResponse(event_stream(request), media_type='text/event-stream',
                             headers={'Cache-Control': 'no-cache', 'X-Accel-Buffering': 'no'})


@router.post('/api/jobs/resume')
def resume_pools(pool: Optional[str] = None):
    """Lift quota pauses now (all pools, or ``?pool=llm:gemini``)."""
    services.scheduler.resume_pools(pool)
    return {'status': 'success', 'pools': services.scheduler.resources.snapshot()}


@router.post('/api/jobs/hold')
def hold(reason: str = 'paused for database maintenance', timeout: float = 600):
    """Stop starting stages and wait until running ones finish (``kb db backup``
    uses it for a consistent copy). Release with /api/jobs/release."""
    resources = services.scheduler.resources
    resources.hold(reason)
    if not resources.wait_idle(timeout):
        resources.release()
        raise ApiError('Jobs are still running; try again later.', 409)
    return {'status': 'success'}


@router.post('/api/jobs/release')
def release():
    services.scheduler.resources.release()
    return {'status': 'success'}


@router.get('/api/jobs/{job_id}')
def job_get(job_id: str):
    job = services.scheduler.get(job_id)
    if job is None:
        raise ApiError(f'Unknown job {job_id}', 404)
    return {'status': 'success', 'job': job}


@router.delete('/api/jobs/{job_id}')
def job_cancel(job_id: str):
    if not services.scheduler.cancel(job_id):
        raise ApiError('No running or queued job with this id', 404)
    return {'status': 'success'}


@router.post('/api/jobs/{job_id}/retry')
def job_retry(job_id: str):
    job = services.scheduler.retry(job_id)
    if job is None:
        raise ApiError('Only failed or cancelled jobs can be retried', 404)
    return {'status': 'success', 'job': job.to_dict()}

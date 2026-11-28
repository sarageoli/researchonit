"""Library sync: compare the PDFs on disk (library folder + shared
bibliography) with the catalog, and process the ones the user picks."""

from __future__ import annotations

from pathlib import Path
from typing import List, Literal

from fastapi import APIRouter
from pydantic import BaseModel, Field

from kb import pdfs
from kb.api import services
from kb.api.routers.ingest import parse_options
from kb.api.services import ApiError
from scripts.ingest_jobs import IngestError
from scripts.summarization import DEFAULT_SUMMARY_KIND

router = APIRouter(tags=['library'])


class SyncRequest(BaseModel):
    paths: List[str] = Field(default_factory=list, description='PDF paths from GET /api/library/sync')
    stages: Literal['parse', 'summarize', 'both'] = 'both'
    summary_kinds: List[str] = Field(default_factory=list)
    summary_model: str = ''


@router.get('/api/library/sync')
def sync_status():
    """Every PDF in LIBRARY_DIR and SHARED_BIB_DIR with its status (new,
    modified, pending, processed, trashed, duplicate) and the papers whose
    PDF is missing. Files are matched by content hash."""
    return {'status': 'success', **pdfs.scan_library()}


def _options(stages: str, body: SyncRequest, actions: List[str]):
    summarize = stages in ('summarize', 'both')
    raw = {'summary_kinds': (body.summary_kinds or [DEFAULT_SUMMARY_KIND]) if summarize else [],
           'summary_model': body.summary_model, 'actions': actions}
    return parse_options(raw)


@router.post('/api/library/sync', status_code=202)
def sync_process(body: SyncRequest):
    """Queue jobs for the chosen PDFs. ``stages``: ``parse`` (parse + embed),
    ``summarize`` (papers already parsed) or ``both``. Only paths listed by
    the scan are accepted; duplicates are skipped."""
    if not body.paths:
        raise ApiError('Choose at least one PDF.')
    scan = {item['path']: item for item in pdfs.scan_library()['items']}
    jobs, skipped = [], []
    parse = body.stages in ('parse', 'both')
    summarize = body.stages in ('summarize', 'both')
    for raw in dict.fromkeys(body.paths):
        item = scan.get(raw)
        if item is None:
            skipped.append({'path': raw, 'reason': 'not in the library folders (scan again)'})
            continue
        path, status = Path(item['path']), item['status']
        try:
            if status in (pdfs.DUPLICATE, pdfs.UNAVAILABLE):
                skipped.append({'path': raw, 'reason': item['detail']})
            elif status in (pdfs.NEW, pdfs.TRASHED):
                if not parse:
                    skipped.append({'path': raw, 'reason': 'not parsed yet: choose Parse or Both'})
                    continue
                jobs.append(services.scheduler.submit_file(path, _options(body.stages, body, [])))
            elif status == pdfs.MODIFIED:
                if not parse:
                    skipped.append({'path': raw, 'reason': 'the PDF changed: parse it again first (Parse or Both)'})
                    continue
                pdfs.repath_source(item['doc_id'], path)
                actions = ['parse'] + (['summarize'] if summarize else [])
                jobs.append(services.scheduler.submit_paper(item['doc_id'], _options(body.stages, body, actions),
                                                            str(path)))
            else:  # processed or pending
                actions = (['parse'] if parse or status == pdfs.PENDING else []) + (['summarize'] if summarize else [])
                jobs.append(services.scheduler.submit_paper(item['doc_id'], _options(body.stages, body, actions),
                                                            str(path)))
        except IngestError as exc:
            skipped.append({'path': raw, 'reason': str(exc)})
    return {'status': 'success', 'jobs': [job.to_dict() for job in jobs], 'skipped': skipped}

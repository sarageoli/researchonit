"""Removing papers: removal plan, trash, restore, permanent deletion."""

from __future__ import annotations

from typing import List, Optional

from fastapi import APIRouter
from pydantic import BaseModel, Field

from kb import library
from kb.api import services
from kb.api.services import ApiError

router = APIRouter(tags=['library'])


class BatchRemove(BaseModel):
    doc_ids: List[str] = Field(default_factory=list)
    purge: bool = False
    keep_pdf: bool = False


def _call(function, *args, **kwargs):
    try:
        return function(*args, **kwargs)
    except library.LibraryError as exc:
        status = 404 if str(exc).startswith('Unknown paper') else 409
        raise ApiError(str(exc), status) from exc


def _purge(doc_id: str):
    # Same slot as embedding writes, so a deletion never races an ingestion.
    with services.scheduler.resources.acquire(['write']):
        return _call(library.purge, doc_id)


def _remove(doc_id: str, purge: bool, keep_pdf: bool) -> dict:
    plan = _call(library.trash, doc_id, keep_pdf=keep_pdf, scheduler=services.scheduler)
    if purge:
        plan = _purge(doc_id)
        plan.status = 'deleted'
    services.notes_cache['at'] = 0.0
    return plan.to_dict()


@router.get('/api/papers/export')
def export_papers(format: str = 'bibtex', doc_ids: str = ''):
    """Papers (all, or ``doc_ids=a,b``) as bibtex, csv or json, for download."""
    from fastapi.responses import Response

    from kb import dbtools

    ids = [d for d in doc_ids.split(',') if d] or None
    try:
        body = dbtools.export(dbtools.paper_records(ids), format)
    except ValueError as exc:
        raise ApiError(str(exc)) from exc
    extension, media = {'bibtex': ('bib', 'application/x-bibtex'), 'csv': ('csv', 'text/csv'),
                        'json': ('json', 'application/json')}[format]
    bom = '\ufeff' if format == 'csv' else ''  # Excel opens UTF-8 CSV correctly with it
    return Response(bom + body, media_type=f'{media}; charset=utf-8',
                    headers={'Content-Disposition': f'attachment; filename=papers.{extension}'})


@router.get('/api/papers/{doc_id}/removal-plan')
def removal_plan(doc_id: str):
    """What removing the paper would touch (nothing changes)."""
    return {'status': 'success', 'plan': _call(library.removal_plan, doc_id, services.scheduler).to_dict()}


@router.delete('/api/papers/{doc_id}')
def remove_paper(doc_id: str, purge: bool = False, keep_pdf: bool = False):
    """Move the paper to the trash (``?purge=true``: delete it permanently)."""
    return {'status': 'success', 'paper': _remove(doc_id, purge, keep_pdf)}


@router.post('/api/papers/batch-delete')
def remove_papers(body: BatchRemove):
    """Trash (or purge) several papers; reports each one's result."""
    if not body.doc_ids:
        raise ApiError('Give at least one doc_id.')
    results, errors = [], {}
    for doc_id in body.doc_ids:
        try:
            results.append(_remove(doc_id, body.purge, body.keep_pdf))
        except ApiError as exc:
            errors[doc_id] = exc.message
    return {'status': 'success' if not errors else 'partial', 'papers': results, 'errors': errors}


@router.post('/api/papers/{doc_id}/restore')
def restore_paper(doc_id: str):
    restored = _call(library.restore, doc_id)
    services.notes_cache['at'] = 0.0
    return {'status': 'success', 'paper': restored}


@router.get('/api/trash')
def trash_list():
    return {'status': 'success', 'papers': library.list_trash()}


@router.delete('/api/trash/{doc_id}')
def purge_paper(doc_id: str):
    """Delete a trashed paper permanently."""
    return {'status': 'success', 'paper': _purge(doc_id).to_dict()}


@router.post('/api/trash/purge')
def purge_old(older_than_days: Optional[float] = None):
    """Empty the trash (all of it, or papers trashed more than N days ago)."""
    days = 0.0 if older_than_days is None else older_than_days
    with services.scheduler.resources.acquire(['write']):
        purged = library.purge_older_than(days)
    return {'status': 'success', 'purged': purged}

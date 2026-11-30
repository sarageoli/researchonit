"""Corpus inventory: exhaustive lists from processed/facets.json."""

from __future__ import annotations

from fastapi import APIRouter
from fastapi.responses import Response

from kb.api.services import ApiError
from scripts import inventory as corpus_inventory
from scripts.facets import FACET_LABELS, FACETS, PROFILE

router = APIRouter(tags=['inventory'])


@router.get('/api/profile')
def profile():
    """The inventory profile this server runs with: its categories (id,
    label, roles), the research domain and example questions for the UI."""
    return {'status': 'success', **PROFILE.to_dict()}


@router.get('/api/inventory')
def inventory(facet: str = '', q: str = '', verified: str = ''):
    """?facet=<category id>&q=&verified=1 -> entries (name, papers with role
    and evidence), counts per facet and coverage. Without a facet: the
    profile's first category."""
    facet = facet or FACETS[0]
    if facet not in FACETS:
        raise ApiError(f'Unknown facet {facet!r}; expected one of {list(FACETS)}')
    store = corpus_inventory.get_inventory()
    rows = store.entries(facet, query=q, verified_only=verified in ('1', 'true'))
    return {'status': 'success', 'facet': facet, 'facets': [{'id': f, 'label': FACET_LABELS[f]} for f in FACETS],
            'counts': store.counts(), 'coverage': store.coverage(), 'entries': rows}


@router.get('/api/inventory/export')
def inventory_export(facet: str = '', q: str = '', format: str = 'csv'):
    """?facet=&q=&format=csv|md -> file download."""
    facet = facet or FACETS[0]
    if facet not in FACETS or format not in ('csv', 'md'):
        raise ApiError('facet must be one of the inventory facets and format csv or md')
    store = corpus_inventory.get_inventory()
    rows = store.entries(facet, query=q)
    if format == 'csv':
        body, media_type = '\ufeff' + corpus_inventory.to_csv(rows), 'text/csv'  # BOM: Excel opens UTF-8 correctly
    else:
        body, media_type = corpus_inventory.to_markdown(facet, rows, store.coverage()), 'text/markdown'
    return Response(body, media_type=f'{media_type}; charset=utf-8',
                    headers={'Content-Disposition': f'attachment; filename=inventory-{facet}.{format}'})

"""Shared state and helpers behind the API routers.

Built once per process: the conversation store, the ingestion queue and the
chat models (one per model ref). Routers call these through the module
(``services.paper_record(...)``) so tests can replace any of them.
"""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional

from kb.catalog import Catalog, get_catalog
from kb.config import ROOT_DIR
from kb.scheduler import Scheduler
from scripts import model_catalog, shared_bib
from scripts.conversations import ConversationStore
from scripts.providers import parse_model_ref
from scripts.rag import MODEL_NAME, RAG_LLM_BACKEND, answer_question, build_chat_model
from scripts.retrieval import get_retriever, reset_retrievers
from scripts.vectorstore import DEFAULT_CHROMA_DIR, DEFAULT_COLLECTION, DEFAULT_SUMMARY_COLLECTION

logger = logging.getLogger('kb.api')

STATIC_DIR = ROOT_DIR / 'static'

# The .env model (MODEL_LLM) is the default; it may carry no provider prefix.
DEFAULT_MODEL_REF = '{}:{}'.format(*parse_model_ref(MODEL_NAME, RAG_LLM_BACKEND))

conversations = ConversationStore(ROOT_DIR / 'logs' / 'conversations')
conversations.import_legacy(ROOT_DIR / 'logs' / 'chat_history.json')

_models: Dict[str, Any] = {}
_models_lock = threading.Lock()


class ApiError(Exception):
    """An error answered as ``{"error": message, **extra}`` with ``status``."""

    def __init__(self, message: str, status: int = 400, **extra: Any):
        super().__init__(message)
        self.message, self.status, self.extra = message, status, extra


def catalog() -> Catalog:
    return get_catalog()


def get_model(ref: Optional[str] = None):
    """Chat model for ``ref`` (default: MODEL_LLM), built once per model and
    reused; RAG_FALLBACK_MODELS are attached by ``build_chat_model``."""
    ref = ref or DEFAULT_MODEL_REF
    with _models_lock:
        if ref not in _models:
            logger.info('Initializing chat model %s', ref)
            _models[ref] = build_chat_model(parse_model_ref(ref)[0], ref)
        return _models[ref]


def resolve_model_ref(model: Optional[str], pipeline: str) -> str:
    """The requested model, checked against the catalog for the pipeline's task."""
    requested = (model or '').strip()
    if not requested or requested in (DEFAULT_MODEL_REF, MODEL_NAME):
        return DEFAULT_MODEL_REF
    option = model_catalog.find(requested)
    task = 'explore' if pipeline == 'agent' else 'answer'
    if option is None:
        raise ApiError(f'Unknown model {requested!r}; see /api/models.')
    if task not in option.tasks:
        raise ApiError(f'{option.label} cannot be used for {task} (no reliable tool calling).')
    usable, reason = model_catalog.availability(option)
    if not usable:
        raise ApiError(f'{option.label} is not available: {reason}.')
    return option.ref


def retriever_for(collection: Optional[str] = None, summary_collection: Optional[str] = None):
    return get_retriever(collection or DEFAULT_COLLECTION, summary_collection or DEFAULT_SUMMARY_COLLECTION,
                         DEFAULT_CHROMA_DIR)


def request_filters(filters: Optional[Dict[str, Any]], paper: Optional[str], papers: Optional[list],
                    retriever) -> Optional[Dict[str, Any]]:
    result: Dict[str, Any] = dict(filters or {})
    names = papers or ([paper] if paper else [])
    if names:
        result['doc_ids'] = [d for name in names for d in retriever.resolve_papers(name)]
    return result or None


def conversation_id_for(conversation_id: Optional[str], pipeline: str, continue_latest: bool = False) -> str:
    """The chat this request belongs to; a new one is created when none is
    given (``continue_latest``: clients without ids keep one thread)."""
    if conversation_id:
        if not conversations.exists(conversation_id):
            raise ApiError(f'Unknown conversation {conversation_id!r}')
        return conversation_id
    if continue_latest and conversations.latest_id():
        return conversations.latest_id()
    return conversations.create(mode=pipeline)['id']


def answer(body, conversation_id: str, model_ref: str, on_token=None):
    """Run the RAG pipeline for a ChatRequest and store the turn."""
    query = body.query.strip()
    retriever = retriever_for(body.collection, body.summary_collection)
    history = conversations.history(conversation_id) if body.include_history else []
    result = answer_question(
        query, history=history, pipeline=body.pipeline, retriever=retriever, model=get_model(model_ref),
        backend=parse_model_ref(model_ref)[0], k=body.k,
        filters=request_filters(body.filters, body.paper, body.papers, retriever),
        hybrid=not body.dense_only, on_token=on_token,
    )
    conversation = conversations.append(conversation_id, query, result.answer, [s.to_dict() for s in result.cited],
                                        mode=body.pipeline, model=model_ref, scope=body.scope)
    return result, conversation


# ----------------------------------------------------------------------
# Papers (reader)
# ----------------------------------------------------------------------


def paper_record(doc_id: str) -> Optional[Dict[str, Any]]:
    """Paper record for the reader endpoints (None if unknown)."""
    meta = retriever_for().paper_meta(doc_id)
    document_path = meta.get('article_path')
    if not document_path or not Path(document_path).is_file():
        return None
    return {
        'doc_id': doc_id,
        'title': meta.get('paper_title') or doc_id,
        'year': meta.get('year'),
        'authors': meta.get('authors', ''),
        'pdf_path': meta.get('pdf_path') or '',
        'document_path': document_path,
        'article_dir': Path(document_path).parent.parent,
    }


def require_paper(doc_id: str) -> Dict[str, Any]:
    if catalog().paper_status(doc_id) == 'trashed':
        raise ApiError(f'{doc_id} was removed from the library (it is in the Trash).', 410, removed=True)
    paper = paper_record(doc_id)
    if paper is None:
        raise ApiError(f'Unknown paper {doc_id}', 404)
    return paper


_NOTES_TTL = 30.0
notes_cache: Dict[str, Any] = {'at': 0.0, 'status': {}}


def notes_status(retriever, papers) -> Dict[str, Optional[str]]:
    """doc_id -> 'edited' | 'generated' | None, cached briefly (the shared
    bib is a synced folder, so it is not rescanned on every request)."""
    if time.time() - notes_cache['at'] > _NOTES_TTL:
        records = []
        for paper in papers:
            meta = retriever.paper_meta(paper['doc_id'])
            records.append({'doc_id': paper['doc_id'], 'pdf_path': meta.get('pdf_path') or '',
                            'document_path': meta.get('article_path') or ''})
        try:
            notes_cache['status'] = shared_bib.notes_status(records, shared_bib.shared_root())
        except OSError as exc:
            logger.warning('Could not read the shared bib: %s', exc)
            notes_cache['status'] = {}
        notes_cache['at'] = time.time()
    return notes_cache['status']


# ----------------------------------------------------------------------
# Ingestion jobs (kb/scheduler.py), started with the app
# ----------------------------------------------------------------------


def _job_finished(job) -> None:
    """The paper's chunks and files changed: the next request rebuilds the
    retrievers (paper list, sections) and rescans the notes status."""
    reset_retrievers()
    notes_cache['at'] = 0.0
    logger.info('Ingestion job %s %s (%s)', job.id, job.status, job.name or job.source)


scheduler = Scheduler(on_job_finished=_job_finished)

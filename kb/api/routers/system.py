"""The UI page, health/status, collections and the OpenAI-compatible endpoints."""

from __future__ import annotations

import time

from fastapi import APIRouter
from fastapi.responses import FileResponse

from kb.api import services
from kb.api.schemas import OpenAIChatRequest
from kb.api.services import ApiError
from scripts.providers import parse_model_ref
from scripts.rag import RAG_LLM_BACKEND, TOP_K
from scripts.vectorstore import (
    DEFAULT_CHROMA_DIR,
    DEFAULT_COLLECTION,
    DEFAULT_SUMMARY_COLLECTION,
    clear_query_cache,
    get_client,
)

router = APIRouter()


@router.get('/', include_in_schema=False)
def web_ui():
    return FileResponse(services.STATIC_DIR / 'chatbot.html')


@router.get('/health', tags=['system'])
def health_check():
    return {'status': 'ok', 'service': 'RAG-API', 'model': services.DEFAULT_MODEL_REF,
            'backend': parse_model_ref(services.DEFAULT_MODEL_REF)[0]}


@router.get('/api/status', tags=['system'])
def api_status():
    return {
        'service': 'ResearchOnIt',
        'status': 'running',
        'config': {
            'model': services.DEFAULT_MODEL_REF, 'backend': RAG_LLM_BACKEND, 'collection': DEFAULT_COLLECTION,
            'summary_collection': DEFAULT_SUMMARY_COLLECTION, 'chroma_dir': DEFAULT_CHROMA_DIR, 'top_k': TOP_K,
        },
        'features': ['hybrid_retrieval', 'inline_citations', 'paper_search', 'stored_summaries', 'conversation_context'],
    }


@router.get('/api/collections', tags=['system'])
def collections():
    try:
        return {'status': 'success', 'collections': [
            {'name': c.name, 'count': c.count()} for c in get_client(DEFAULT_CHROMA_DIR).list_collections()
        ]}
    except Exception as exc:
        services.logger.error('Collection listing error: %s', exc)
        raise ApiError(str(exc), 500) from exc


@router.post('/api/clear-cache', tags=['system'])
def clear_cache():
    clear_query_cache()
    return {'status': 'success', 'message': 'Query embedding cache cleared'}


# ----------------------------------------------------------------------
# OpenAI-compatible endpoints (for other chat clients)
# ----------------------------------------------------------------------


@router.post('/api/v1/chat/completions', tags=['openai-compatible'])
def openai_chat(body: OpenAIChatRequest):
    query = next((m.get('content', '') for m in reversed(body.messages) if m.get('role') == 'user'), '')
    if not query:
        raise ApiError('No user message found')
    try:
        result = services.answer_question(query, pipeline='chain', model=services.get_model(),
                                          backend=parse_model_ref(services.DEFAULT_MODEL_REF)[0])
    except Exception as exc:
        services.logger.error('OpenAI compat error: %s', exc, exc_info=True)
        raise ApiError(str(exc), 500) from exc
    references = '\n'.join(f'[{s.n}] {s.citation()}' for s in result.cited)
    content = result.answer + (f'\n\nReferences\n{references}' if references else '')
    return {
        'id': f'rag-{int(time.time() * 1000)}',
        'object': 'chat.completion',
        'created': int(time.time()),
        'model': services.DEFAULT_MODEL_REF,
        'choices': [{'index': 0, 'message': {'role': 'assistant', 'content': content}, 'finish_reason': 'stop'}],
    }


@router.get('/api/v1/models', tags=['openai-compatible'])
def openai_models():
    return {'object': 'list', 'data': [{'id': services.DEFAULT_MODEL_REF, 'object': 'model', 'owned_by': 'RAG-System'}]}

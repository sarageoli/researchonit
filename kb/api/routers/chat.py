"""Questions, saved conversations and the model menu."""

from __future__ import annotations

import json
import queue
import threading
from typing import Any, Dict, Optional

from fastapi import APIRouter
from fastapi.responses import JSONResponse, StreamingResponse

from kb.api import services
from kb.api.schemas import ChatRequest, ConversationCreate
from kb.api.services import ApiError
from scripts import model_catalog
from scripts.providers import parse_model_ref

router = APIRouter(tags=['chat'])


def _prepare(body: ChatRequest, continue_latest: bool) -> tuple[str, str]:
    if not body.query.strip():
        raise ApiError('Query required')
    model_ref = services.resolve_model_ref(body.model, body.pipeline)
    return model_ref, services.conversation_id_for(body.conversation_id, body.pipeline, continue_latest)


@router.post('/api/chat')
def chat(body: ChatRequest):
    """One answer as JSON. Without conversation_id the latest chat continues."""
    model_ref, conversation_id = _prepare(body, continue_latest=True)
    try:
        result, conversation = services.answer(body, conversation_id, model_ref)
    except Exception as exc:
        services.logger.error('Chat query error: %s', exc, exc_info=True)
        return JSONResponse({'error': str(exc), 'type': type(exc).__name__}, status_code=500)
    payload = result.to_dict()
    payload.update({'status': 'success', 'query': payload.pop('question'), 'conversation': conversation,
                    'context_messages': conversation['message_count']})
    return payload


@router.post('/api/chat/stream')
def chat_stream(body: ChatRequest):
    """NDJSON events: start (conversation id), token (chain only), response
    (answer + cited sources + model), done | error. A missing conversation_id
    starts a new chat."""
    model_ref, conversation_id = _prepare(body, continue_latest=False)

    def line(event: Dict[str, Any]) -> str:
        return json.dumps(event) + '\n'

    def generate():
        # The pipeline runs in its own thread and pushes events; this
        # generator (iterated in Starlette's threadpool) forwards them.
        events: 'queue.Queue[Optional[str]]' = queue.Queue()
        yield line({'event': 'start', 'query': body.query, 'conversation_id': conversation_id})

        def worker():
            try:
                result, conversation = services.answer(
                    body, conversation_id, model_ref,
                    on_token=lambda t: events.put(line({'event': 'token', 'text': t})))
                events.put(line({'event': 'response', 'text': result.answer, 'pipeline': result.pipeline,
                                 'sources': [s.to_dict() for s in result.cited],
                                 'invalid_citations': result.invalid_citations,
                                 'model': result.model, 'model_ref': model_ref, 'fallback': result.fallback,
                                 'route': result.route, 'facet': result.facet, 'role': result.role,
                                 'conversation': conversation}))
                events.put(line({'event': 'done'}))
            except Exception as exc:
                services.logger.error('Stream error: %s', exc, exc_info=True)
                events.put(line({'event': 'error', 'message': str(exc)}))
            finally:
                events.put(None)

        threading.Thread(target=worker, daemon=True).start()
        while (event := events.get()) is not None:
            yield event

    return StreamingResponse(generate(), media_type='application/x-ndjson', headers={'X-Accel-Buffering': 'no'})


# ----------------------------------------------------------------------
# Conversations (saved chats, capped at CHAT_MAX_CONVERSATIONS)
# ----------------------------------------------------------------------


@router.get('/api/conversations')
def conversation_list():
    store = services.conversations
    return {'status': 'success', 'conversations': store.list(), 'max_conversations': store.max_conversations}


@router.post('/api/conversations', status_code=201)
def conversation_create(body: Optional[ConversationCreate] = None):
    body = body or ConversationCreate()
    return {'status': 'success',
            'conversation': services.conversations.create(mode=body.mode, scope=body.scope, model=body.model)}


@router.get('/api/conversations/{conversation_id}')
def conversation_get(conversation_id: str):
    try:
        return {'status': 'success', 'conversation': services.conversations.get(conversation_id)}
    except KeyError as exc:
        raise ApiError(f'Unknown conversation {conversation_id}', 404) from exc


@router.patch('/api/conversations/{conversation_id}')
def conversation_update(conversation_id: str, changes: Dict[str, Any]):
    try:
        return {'status': 'success', 'conversation': services.conversations.update_meta(conversation_id, **changes)}
    except KeyError as exc:
        raise ApiError(f'Unknown conversation {conversation_id}', 404) from exc


@router.delete('/api/conversations/{conversation_id}')
def conversation_delete(conversation_id: str):
    try:
        services.conversations.delete(conversation_id)
    except KeyError as exc:
        raise ApiError(f'Unknown conversation {conversation_id}', 404) from exc
    return {'status': 'success'}


# ----------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------


@router.get('/api/models')
def models(task: str = 'answer'):
    """?task=answer|explore -> catalog options with availability; ``default``
    is MODEL_LLM (kept selectable even when it is not in the catalog)."""
    try:
        options = model_catalog.describe(task)
    except ValueError as exc:
        raise ApiError(str(exc)) from exc
    default = services.DEFAULT_MODEL_REF
    if not any(o['ref'] == default for o in options):
        provider, name = parse_model_ref(default)
        options.insert(0, {'ref': default, 'label': name, 'alias': '', 'provider': provider,
                           'available': True, 'reason': '', 'free': True, 'preview': False,
                           'note': 'MODEL_LLM from .env'})
    for option in options:
        option['default'] = option['ref'] == default
    return {'status': 'success', 'task': task, 'default': default, 'models': options}

"""Request bodies. Responses keep the JSON shapes the UI already reads."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field

from scripts.rag import TOP_K


class _Body(BaseModel):
    model_config = ConfigDict(extra='ignore')


class RetrieveRequest(_Body):
    query: str = ''
    k: int = TOP_K
    paper: Optional[str] = None
    papers: Optional[List[str]] = None
    filters: Optional[Dict[str, Any]] = None
    collection: Optional[str] = None
    summary_collection: Optional[str] = None
    dense_only: bool = False


class ChatRequest(RetrieveRequest):
    """A question. Without ``conversation_id`` a new chat starts (the
    non-streaming /api/chat continues the latest one instead)."""
    pipeline: str = Field('chain', description='chain (one retrieval) | agent (multi-step)')
    model: Optional[str] = Field(None, description='Catalog ref or alias; default MODEL_LLM')
    conversation_id: Optional[str] = None
    include_history: bool = True
    scope: Any = None


class ConversationCreate(_Body):
    mode: Optional[str] = None
    scope: Any = None
    model: Optional[str] = None


class NoteSave(_Body):
    kind: str = 'narrative'
    content: str = ''
    base_mtime: Any = None
    force: bool = False


class OpenAIChatRequest(_Body):
    messages: List[Dict[str, Any]] = Field(default_factory=list)

"""Settings panel: the main settings (kb.settings) and the editable,
versioned summary prompts (scripts.summary_prompts)."""

from __future__ import annotations

from typing import Any, Dict, Optional

from fastapi import APIRouter
from pydantic import BaseModel, Field

from kb import settings
from kb.api.services import ApiError
from scripts import summary_prompts

router = APIRouter(tags=['settings'])


class SettingsUpdate(BaseModel):
    values: Dict[str, Any] = Field(default_factory=dict, description='setting name -> new value')


class PromptUpdate(BaseModel):
    text: str
    note: str = Field('', description='Changelog line: what changed and why')


class PromptRestore(BaseModel):
    version: int = Field(..., ge=0, description='0 = the built-in prompt')
    note: str = ''


@router.get('/api/settings')
def settings_get():
    """Editable settings with their current value, whether each applies now or
    after a restart, and which providers have an API key (never the key)."""
    return {'status': 'success', **settings.describe()}


@router.put('/api/settings')
def settings_put(body: SettingsUpdate):
    try:
        return {'status': 'success', **settings.update(body.values)}
    except settings.SettingsError as exc:
        raise ApiError(str(exc)) from exc


@router.delete('/api/settings/{name}')
def settings_reset(name: str):
    try:
        return {'status': 'success', **settings.reset(name)}
    except settings.SettingsError as exc:
        raise ApiError(str(exc)) from exc


@router.get('/api/settings/prompts')
def prompts_overview():
    return {'status': 'success', 'kinds': summary_prompts.overview(), 'changelog': summary_prompts.changelog(limit=50)}


@router.get('/api/settings/prompts/changelog')
def prompts_changelog(kind: Optional[str] = None, limit: int = 200):
    return {'status': 'success', 'changelog': summary_prompts.changelog(kind, max(1, min(limit, 1000)))}


def _prompt_call(fn, *args):
    try:
        return {'status': 'success', **fn(*args)}
    except summary_prompts.PromptError as exc:
        raise ApiError(str(exc)) from exc


@router.get('/api/settings/prompts/{kind}')
def prompt_get(kind: str):
    """The prompt in use, the built-in one, its versions and the fixed parts
    that are always sent with it (system prompt, rules, output schema)."""
    return _prompt_call(summary_prompts.describe, kind)


@router.put('/api/settings/prompts/{kind}')
def prompt_put(kind: str, body: PromptUpdate):
    """Save a new version and use it for the next summaries of this kind."""
    return _prompt_call(summary_prompts.save, kind, body.text, body.note)


@router.post('/api/settings/prompts/{kind}/restore')
def prompt_restore(kind: str, body: PromptRestore):
    return _prompt_call(summary_prompts.restore, kind, body.version, body.note)

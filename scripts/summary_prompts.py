"""User-editable summary prompts, versioned, with a changelog.

What a user may change is the *guidance* of each summary kind: the text
that says what to cover and how (``SUMMARY_KIND_GUIDANCE`` in
summarization.py is the built-in version 0). Everything that keeps the output
usable stays fixed and is always added around it: the system prompt (the
paper is data, never instructions), the code-availability rule, and, for
structured kinds, the JSON schema the answer is validated against (with one
repair attempt). An edited prompt can change emphasis and style, not the
structure of the result.

Store: ``DATA_DIR/prompts/summary_prompts.json``

    {"kinds": {"brief": {"active": 2, "versions": [
        {"version": 1, "text": "...", "note": "shorter", "created_at": "..."},
        {"version": 2, ...}]}}}

Every save adds a version (nothing is overwritten), ``active`` names the one
in use (0 = built-in), and restoring an old version just moves ``active``.
The file is replaced atomically; if it is unreadable the built-in prompts are
used and the file is left untouched for inspection.
"""

from __future__ import annotations

import json
import logging
import re
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from .fileio import atomic_write_text

logger = logging.getLogger(__name__)

MIN_CHARS = 20
MAX_CHARS = 6000
MAX_NOTE_CHARS = 300
MAX_VERSIONS = 50  # per kind; the oldest non-active versions are dropped beyond this
_CONTROL = re.compile(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]')
_lock = threading.Lock()


class PromptError(ValueError):
    """The edit was refused (unknown kind, empty or too long text, ...)."""


def store_path() -> Path:
    from kb.config import get_settings

    return get_settings().data_dir / 'prompts' / 'summary_prompts.json'


def _defaults() -> Dict[str, str]:
    from .summarization import SUMMARY_KIND_GUIDANCE

    return {kind: text.strip() for kind, text in SUMMARY_KIND_GUIDANCE.items()}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec='seconds').replace('+00:00', 'Z')


def _load() -> Dict[str, Any]:
    path = store_path()
    if not path.is_file():
        return {'kinds': {}}
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
        if not isinstance(data, dict) or not isinstance(data.get('kinds'), dict):
            raise ValueError('unexpected layout')
        return data
    except (OSError, ValueError) as exc:
        logger.warning('Summary prompts store %s is unreadable (%s): using the built-in prompts.', path, exc)
        return {'kinds': {}, '_unreadable': True}


def _save(data: Dict[str, Any]) -> None:
    if data.get('_unreadable'):
        raise PromptError(f'{store_path()} is unreadable: fix or remove it before editing prompts.')
    path = store_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(path, json.dumps(data, ensure_ascii=False, indent=2), newline='\n')


def _entry(data: Dict[str, Any], kind: str) -> Dict[str, Any]:
    entry = data['kinds'].get(kind)
    if not isinstance(entry, dict):
        entry = {'active': 0, 'versions': []}
    entry.setdefault('active', 0)
    entry.setdefault('versions', [])
    return entry


def _check_kind(kind: str) -> None:
    if kind not in _defaults():
        raise PromptError(f'Unknown summary kind {kind!r}; expected one of {sorted(_defaults())}.')


def _clean(text: str) -> str:
    text = _CONTROL.sub('', (text or '').replace('\r\n', '\n')).strip()
    if len(text) < MIN_CHARS:
        raise PromptError(f'The prompt is too short (at least {MIN_CHARS} characters).')
    if len(text) > MAX_CHARS:
        raise PromptError(f'The prompt is too long (at most {MAX_CHARS} characters).')
    return text


def guidance(kind: str) -> str:
    """The guidance in use for ``kind`` (the edited version, else built-in)."""
    return active(kind)['text']


def active(kind: str) -> Dict[str, Any]:
    """{'version', 'text'} of the prompt in use; version 0 is the built-in one."""
    defaults = _defaults()
    entry = _entry(_load(), kind)
    for version in entry['versions']:
        if version.get('version') == entry['active'] and isinstance(version.get('text'), str):
            return {'version': version['version'], 'text': version['text']}
    return {'version': 0, 'text': defaults.get(kind, '')}


def locked_parts(kind: str) -> Dict[str, Any]:
    """The fixed parts sent with every prompt of this kind (shown read-only)."""
    from .summarization import CODE_RULE, SUMMARY_KIND_REGISTRY, SYSTEM_PROMPT

    schema = SUMMARY_KIND_REGISTRY.get(kind)
    return {'system_prompt': SYSTEM_PROMPT, 'code_rule': CODE_RULE.strip(),
            'output': 'JSON validated against a schema' if schema is not None else 'Markdown prose',
            'fields': list(schema.model_fields) if schema is not None else []}


def describe(kind: str) -> Dict[str, Any]:
    _check_kind(kind)
    entry = _entry(_load(), kind)
    current = active(kind)
    return {'kind': kind, 'active': current['version'], 'text': current['text'], 'default': _defaults()[kind],
            'customized': current['version'] != 0, 'locked': locked_parts(kind),
            'versions': [{k: v for k, v in item.items()} for item in reversed(entry['versions'])],
            'limits': {'min': MIN_CHARS, 'max': MAX_CHARS}}


def overview() -> List[Dict[str, Any]]:
    data = _load()
    result = []
    for kind in _defaults():
        entry = _entry(data, kind)
        result.append({'kind': kind, 'active': active(kind)['version'], 'versions': len(entry['versions'])})
    return result


def save(kind: str, text: str, note: str = '') -> Dict[str, Any]:
    """Add a new version and make it active. Saving the text already in use
    is a no-op; the note is the changelog line ("why it changed")."""
    _check_kind(kind)
    text = _clean(text)
    note = _CONTROL.sub('', note or '').strip()[:MAX_NOTE_CHARS]
    with _lock:
        data = _load()
        entry = _entry(data, kind)
        if text == active(kind)['text']:
            return describe(kind)
        number = max([v.get('version', 0) for v in entry['versions']] + [0]) + 1
        entry['versions'].append({'version': number, 'text': text, 'note': note or 'edited', 'created_at': _now()})
        entry['active'] = number
        _prune(entry)
        data['kinds'][kind] = entry
        _log(data, kind, number, note or 'edited')
        _save(data)
    return describe(kind)


def restore(kind: str, version: int, note: str = '') -> Dict[str, Any]:
    """Use an earlier version again (0 = the built-in prompt)."""
    _check_kind(kind)
    with _lock:
        data = _load()
        entry = _entry(data, kind)
        if version != 0 and not any(v.get('version') == version for v in entry['versions']):
            raise PromptError(f'No version {version} of the {kind} prompt.')
        entry['active'] = version
        data['kinds'][kind] = entry
        _log(data, kind, version, note or ('back to the built-in prompt' if version == 0 else f'restored v{version}'))
        _save(data)
    return describe(kind)


def changelog(kind: Optional[str] = None, limit: int = 200) -> List[Dict[str, Any]]:
    """Every change, newest first: which version became active and why."""
    items = [item for item in _load().get('changelog', []) if not kind or item.get('kind') == kind]
    return list(reversed(items))[:limit]


def _log(data: Dict[str, Any], kind: str, version: int, note: str) -> None:
    log = data.setdefault('changelog', [])
    log.append({'at': _now(), 'kind': kind, 'version': version, 'note': note})
    del log[:-1000]


def _prune(entry: Dict[str, Any]) -> None:
    versions = entry['versions']
    while len(versions) > MAX_VERSIONS:
        oldest = next((v for v in versions if v.get('version') != entry['active']), None)
        if oldest is None:
            break
        versions.remove(oldest)

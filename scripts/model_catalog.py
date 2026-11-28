"""Curated models per task: the single source of truth for the UI model menu,
the CLI ``--list-models`` / aliases and docs/MODELS.md.

Tasks:
    answer   chain RAG (one grounded, cited answer)
    explore  agent RAG (needs reliable tool calling)
    summary  full-context paper summaries (needs structured JSON output)
    vision   figure descriptions (needs image input)

Rationale for each entry is in docs/MODELS.md. Free OpenRouter models rotate
often, so ``available`` also checks a cached copy of OpenRouter's catalog.

Local and OpenAI models are discovered rather than curated (``discover``):
every chat model installed in Ollama (with the capabilities Ollama reports:
tools, vision, context length), the models of an OpenAI-compatible local
server (LOCAL_LLM_BASE_URL) and, with OPENAI_API_KEY, OpenAI's chat models.
``context_window`` / ``budget`` size prompts to the model actually used.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .providers import PROVIDERS, missing_setting, parse_model_ref

logger = logging.getLogger(__name__)

TASKS = ('answer', 'explore', 'summary', 'vision')
OPENROUTER_CACHE = Path(__file__).resolve().parents[1] / 'logs' / 'openrouter_models.json'
OPENROUTER_CACHE_TTL = 24 * 3600
# Context windows. Ollama's num_ctx is set per request, capped here because
# the KV cache must fit in (V)RAM (8192 suits a 4 GB GPU); an OpenAI-compatible
# local server has its context fixed at load time, so it is configured.
OLLAMA_NUM_CTX = int(os.getenv('OLLAMA_NUM_CTX', 8192))
LOCAL_LLM_CONTEXT = int(os.getenv('LOCAL_LLM_CONTEXT', 8192))
LOCAL_LLM_TOOLS = os.getenv('LOCAL_LLM_TOOLS', 'false').strip().lower() in ('1', 'true', 'yes')
OPENAI_CONTEXT = int(os.getenv('OPENAI_CONTEXT', 128000))
DEFAULT_REMOTE_CONTEXT = 128000
DISCOVERY_TTL = 60.0
CHARS_PER_TOKEN = 3.0  # conservative for tables, formulas and non-English text


@dataclass(frozen=True)
class ModelOption:
    ref: str
    label: str
    alias: str
    tasks: Tuple[str, ...]
    tools: bool
    structured_output: bool
    vision: bool
    context: int
    free: bool
    preview: bool = False
    note: str = ''
    defaults: Tuple[str, ...] = field(default=())  # tasks this model is the default for

    @property
    def provider(self) -> str:
        return parse_model_ref(self.ref)[0]


CATALOG: Tuple[ModelOption, ...] = (
    ModelOption(
        'gemini:gemini-3.8-flash', 'Gemini 3.8 Flash', 'flash',
        ('answer', 'explore', 'summary', 'vision'), tools=True, structured_output=True, vision=True,
        context=1_048_576, free=True, defaults=('answer', 'explore', 'summary'),
        note='Best all-round: 1M context, native JSON schema and function calling.'),
    ModelOption(
        'gemini:gemini-3.5-flash-lite', 'Gemini 3.5 Flash-Lite', 'flash-lite',
        ('answer', 'explore', 'summary', 'vision'), tools=True, structured_output=True, vision=True,
        context=1_048_576, free=True, defaults=('vision',),
        note='Fastest, most free-tier headroom; use when 3.8 Flash quota runs out.'),
    ModelOption(
        'gemini:gemini-3.1-pro-preview', 'Gemini 3.1 Pro', 'pro',
        ('answer', 'explore', 'summary'), tools=True, structured_output=True, vision=True,
        context=1_048_576, free=False, preview=True,
        note='Deepest reasoning for hard comparative questions; preview, tight quota.'),
    ModelOption(
        'openrouter:nvidia/nemotron-3-super-120b-a12b:free', 'Nemotron 3 Super', 'nemotron',
        ('answer', 'explore', 'summary'), tools=True, structured_output=True, vision=False,
        context=262_144, free=True,
        note='Strongest free OpenRouter model with tools and structured output; rate-limited, '
             'and the free endpoint logs prompts (do not send confidential papers).'),
    ModelOption(
        'openrouter:nvidia/nemotron-3-ultra-550b-a55b:free', 'Nemotron 3 Ultra', 'nemotron-ultra',
        ('answer',), tools=True, structured_output=False, vision=False,
        context=1_048_576, free=True,
        note='Strong reasoning but no response_format, so not offered for summaries.'),
)

_BY_REF = {m.ref: m for m in CATALOG}
_BY_ALIAS = {m.alias: m for m in CATALOG}


def options(task: Optional[str] = None, discovered: bool = False) -> List[ModelOption]:
    """Curated models for ``task``; with ``discovered`` also the local /
    OpenAI models found by ``discover``."""
    pool = list(CATALOG) + (discover() if discovered else [])
    if task is None:
        return pool
    if task not in TASKS:
        raise ValueError(f'Unknown task {task!r}; expected one of {TASKS}')
    return [m for m in pool if task in m.tasks]


def default_ref(task: str) -> str:
    """The catalog default for ``task``; env overrides (MODEL_LLM, ...) are
    applied by the callers, which keep their own env-based defaults."""
    return next(m.ref for m in options(task) if task in m.defaults)


def find(ref_or_alias: str, discovered: bool = True) -> Optional[ModelOption]:
    value = (ref_or_alias or '').strip()
    if value in _BY_ALIAS:
        return _BY_ALIAS[value]
    if value in _BY_REF:
        return _BY_REF[value]
    provider, name = parse_model_ref(value)
    if f'{provider}:{name}' in _BY_REF:
        return _BY_REF[f'{provider}:{name}']
    if discovered and value:
        found = {m.ref: m for m in discover()}
        return found.get(f'{provider}:{name}') or found.get(value)
    return None


def resolve(ref_or_alias: str, task: Optional[str] = None, warn: bool = True) -> str:
    """Alias or ref -> full ref. Refs outside the catalog are passed through
    (with a warning) so new models can be tried without editing the catalog."""
    option = find(ref_or_alias, discovered=False)
    if option is not None:
        if task and task not in option.tasks and warn:
            logger.warning('%s is not recommended for %s (see --list-models).', option.label, task)
        return option.ref
    listed_live = {name for name, p in PROVIDERS.items() if p.discover or p.local}
    if warn and ref_or_alias and parse_model_ref(ref_or_alias)[0] not in listed_live:
        logger.warning('Model %r is not in the catalog (scripts/model_catalog.py); using it as given.', ref_or_alias)
    return ref_or_alias


# ----------------------------------------------------------------------
# Availability
# ----------------------------------------------------------------------


def _openrouter_ids() -> Optional[set]:
    """Model ids currently listed by OpenRouter (cached for a day), or None
    when the catalog cannot be fetched (offline): then nothing is disabled."""
    try:
        if OPENROUTER_CACHE.is_file() and time.time() - OPENROUTER_CACHE.stat().st_mtime < OPENROUTER_CACHE_TTL:
            return set(json.loads(OPENROUTER_CACHE.read_text(encoding='utf-8')))
    except (OSError, ValueError):
        pass
    try:
        import requests

        response = requests.get(f"{PROVIDERS['openrouter'].base_url}/models", timeout=8)
        response.raise_for_status()
        ids = sorted(m['id'] for m in response.json().get('data', []))
        OPENROUTER_CACHE.parent.mkdir(parents=True, exist_ok=True)
        OPENROUTER_CACHE.write_text(json.dumps(ids), encoding='utf-8')
        return set(ids)
    except Exception as exc:  # network errors must never break the UI
        logger.info('OpenRouter catalog not reachable (%s); skipping the availability check.', exc)
        return None


def availability(option: ModelOption, openrouter_ids: Optional[set] = None) -> Tuple[bool, str]:
    """(usable, reason when not)."""
    provider = option.provider
    if provider in PROVIDERS:
        missing = missing_setting(provider)
        if missing:
            return False, f'Set {missing} in .env'
    if provider == 'openrouter' and openrouter_ids is not None:
        if parse_model_ref(option.ref)[1] not in openrouter_ids:
            return False, 'No longer listed by OpenRouter'
    return True, ''


def describe(task: str, check_remote: bool = True) -> List[Dict[str, Any]]:
    """Options for ``task`` (curated and discovered) as JSON-ready dicts with availability."""
    ids = _openrouter_ids() if check_remote and any(m.provider == 'openrouter' for m in options(task)) else None
    result = []
    for option in options(task, discovered=True):
        usable, reason = availability(option, ids)
        data = asdict(option)
        data.update(provider=option.provider, available=usable, reason=reason, default=task in option.defaults)
        result.append(data)
    return result


def format_table(task: str) -> str:
    """Plain-text catalog for ``--list-models``."""
    lines = [f'Models for {task} (use the alias or the full ref with --model / --summary-model):', '']
    for option in options(task, discovered=True):
        usable, reason = availability(option)
        flags = ', '.join(f for f, on in (('default', task in option.defaults), ('local', option.provider in ('ollama', 'local')),
                                          ('free tier', option.free and option.provider not in ('ollama', 'local')),
                                          ('preview', option.preview)) if on)
        state = '' if usable else f'  [unavailable: {reason}]'
        lines.append(f'  {option.alias or "-":<15} {option.ref}{state}')
        lines.append(f'  {"":<15} {option.label} ({flags or "paid"}): {option.note}')
    return '\n'.join(lines)


def summary_model_arg(value: str) -> str:
    """argparse ``type`` for --summary-model: resolves catalog aliases."""
    return resolve(value, 'summary')


class ListModelsAction(argparse.Action):
    """``--list-models``: print the catalog for the given tasks and exit
    (works without the script's required arguments, like --help)."""

    def __init__(self, option_strings, dest, tasks: Tuple[str, ...] = ('summary', 'vision'), **kwargs):
        self.tasks = tasks
        super().__init__(option_strings, dest, nargs=0, default=argparse.SUPPRESS, **kwargs)

    def __call__(self, parser, namespace, values, option_string=None):
        print('\n\n'.join(format_table(task) for task in self.tasks))
        parser.exit()


# ----------------------------------------------------------------------
# Discovery: Ollama, OpenAI-compatible local servers, OpenAI
# ----------------------------------------------------------------------

_discovery: Dict[str, Any] = {'at': float('-inf'), 'options': []}
_discovery_lock = threading.Lock()
# OpenAI's /models also lists embedding, audio, image and moderation models.
_OPENAI_CHAT = re.compile(r'^(gpt-|o\d|chatgpt)', re.I)
_OPENAI_NOT_CHAT = re.compile(r'(audio|realtime|transcribe|tts|image|search|embedding|moderation|instruct)', re.I)
_NOT_CHAT_EXTRA = re.compile(r'(whisper|guard|ocr|embed)', re.I)  # other providers' non-chat models


def _ollama_options() -> List[ModelOption]:
    import requests

    from concurrent.futures import ThreadPoolExecutor

    base = PROVIDERS['ollama'].base_url
    tags = requests.get(f'{base}/api/tags', timeout=2).json().get('models', [])

    def show(tag):
        try:
            return tag, requests.post(f'{base}/api/show', json={'model': tag.get('name') or tag.get('model')},
                                      timeout=5).json()
        except Exception:
            return tag, None

    found = []
    with ThreadPoolExecutor(max_workers=max(1, min(8, len(tags)))) as pool:
        shown = list(pool.map(show, tags))
    for tag, show in shown:
        name = tag.get('name') or tag.get('model')
        if show is None:
            continue
        capabilities = set(show.get('capabilities') or ['completion'])
        if 'completion' not in capabilities:  # embedding models
            continue
        info = show.get('model_info') or {}
        native = next((int(v) for k, v in info.items() if k.endswith('.context_length')), 0) or OLLAMA_NUM_CTX
        context = min(native, OLLAMA_NUM_CTX)
        tools, vision = 'tools' in capabilities, 'vision' in capabilities
        tasks = ('answer', 'summary') + (('explore',) if tools else ()) + (('vision',) if vision else ())
        size = (tag.get('details') or {}).get('parameter_size', '')
        found.append(ModelOption(
            f'ollama:{name}', f'{name} (Ollama)', '', tasks, tools=tools, structured_output=True, vision=vision,
            context=context, free=True,
            note=f'Local{f" · {size}" if size else ""} · {context:,}-token context'
                 f'{f" (model max {native:,}; raise OLLAMA_NUM_CTX)" if native > context else ""}'))
    return found


def _openai_compatible_options(provider: str) -> List[ModelOption]:
    import requests

    config = PROVIDERS[provider]
    headers = {'Authorization': f'Bearer {config.api_key}'} if config.api_key else {}
    if provider == 'anthropic':  # its /models endpoint wants the native headers
        headers.update({'x-api-key': config.api_key, 'anthropic-version': '2023-06-01'})
    response = requests.get(f'{config.openai_base_url}/models', headers=headers, timeout=4)
    response.raise_for_status()
    data = response.json().get('data', [])
    found = []
    for item in sorted(data, key=lambda m: m.get('id', '')):
        model_id = item.get('id', '')
        if provider == 'openai':
            if not _OPENAI_CHAT.match(model_id) or _OPENAI_NOT_CHAT.search(model_id):
                continue
            found.append(ModelOption(f'openai:{model_id}', f'{model_id} (OpenAI)', '',
                                     ('answer', 'explore', 'summary', 'vision'), tools=True, structured_output=True,
                                     vision=True, context=OPENAI_CONTEXT, free=False, note='OpenAI API (paid)'))
        elif not config.local:
            if _OPENAI_NOT_CHAT.search(model_id) or _NOT_CHAT_EXTRA.search(model_id):
                continue
            label = config.label or provider
            found.append(ModelOption(f'{provider}:{model_id}', f'{model_id} ({label})', '',
                                     ('answer', 'explore', 'summary'), tools=True, structured_output=True,
                                     vision=False, context=config.context, free=False,
                                     note=f'{label} API · {config.context:,}-token context assumed '
                                          f'({provider.upper()}_CONTEXT)'))
        else:
            tasks = ('answer', 'summary') + (('explore',) if LOCAL_LLM_TOOLS else ())
            found.append(ModelOption(f'local:{model_id}', f'{model_id} (local server)', '', tasks,
                                     tools=LOCAL_LLM_TOOLS, structured_output=True, vision=False,
                                     context=LOCAL_LLM_CONTEXT, free=True,
                                     note=f'Local OpenAI-compatible server · {LOCAL_LLM_CONTEXT:,}-token context'))
    return found


def _discover_now() -> List[ModelOption]:
    from concurrent.futures import ThreadPoolExecutor

    sources = [('ollama', _ollama_options)]
    if not missing_setting('local'):
        sources.append(('local', lambda: _openai_compatible_options('local')))
    for name, config in PROVIDERS.items():  # OpenAI, Anthropic, Mistral, ... and CUSTOM_PROVIDERS
        if config.discover and not missing_setting(name):
            sources.append((name, lambda name=name: _openai_compatible_options(name)))

    def run(source):
        name, fetch = source
        try:
            return fetch()
        except Exception as exc:  # server not running: nothing to offer
            logger.debug('Model discovery for %s failed: %s', name, exc)
            return []

    with ThreadPoolExecutor(max_workers=len(sources)) as pool:
        return [option for found in pool.map(run, sources) for option in found]


def _refresh_in_background() -> None:
    def work():
        try:
            options = _discover_now()
            with _discovery_lock:
                _discovery.update(at=time.monotonic(), options=options)
        finally:
            _discovery['refreshing'] = False

    with _discovery_lock:
        if _discovery.get('refreshing'):
            return
        _discovery['refreshing'] = True
    threading.Thread(target=work, name='model-discovery', daemon=True).start()


def discover(refresh: bool = False) -> List[ModelOption]:
    """Models found on the configured local servers (and OpenAI, with a key).
    Only the very first call waits for the servers; afterwards the last list
    is returned at once and refreshed in the background once it is older
    than a minute, so a chat request or the model menu never waits for it.
    Unreachable servers simply contribute nothing."""
    with _discovery_lock:
        known = _discovery['at'] != float('-inf')
        stale = time.monotonic() - _discovery['at'] >= DISCOVERY_TTL
        cached = list(_discovery['options'])
    if known and not refresh:
        if stale:
            _refresh_in_background()
        return cached
    options = _discover_now()
    with _discovery_lock:
        _discovery.update(at=time.monotonic(), options=options)
        return list(options)


# ----------------------------------------------------------------------
# Context windows and prompt budgets
# ----------------------------------------------------------------------


def context_window(ref: str) -> int:
    """Tokens the model can take for prompt + answer, as it will be run."""
    option = find(ref)
    if option is not None:
        return option.context
    provider = parse_model_ref(ref)[0]
    fixed = {'ollama': OLLAMA_NUM_CTX, 'local': LOCAL_LLM_CONTEXT, 'openai': OPENAI_CONTEXT}
    if provider in fixed:
        return fixed[provider]
    config = PROVIDERS.get(provider)
    return config.context if config is not None and config.discover else DEFAULT_REMOTE_CONTEXT


def budget(ref: str, max_output_tokens: int, overhead_tokens: int = 1000) -> Tuple[int, int]:
    """(input characters, output tokens) that fit the model's context: the
    answer gets ``max_output_tokens`` but at most a quarter of a small window."""
    window = context_window(ref)
    output = min(max_output_tokens, max(512, window // 4))
    return max(2000, int((window - output - overhead_tokens) * CHARS_PER_TOKEN)), output


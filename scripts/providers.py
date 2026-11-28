"""LLM / embedding providers reachable through an OpenAI-compatible API.

Model references may carry a provider prefix: ``gemini:gemini-3.8-flash``,
``openrouter:nvidia/nemotron-3-ultra-550b-a55b:free``, ``openai:gpt-5-mini``,
``ollama:qwen3:8b`` or ``local:my-model``. Without a prefix the caller's
default provider is used (OpenRouter ids contain '/', Gemini ids start with
'gemini-').

Providers
- remote, with an API key: ``openrouter``, ``gemini``, ``openai``
  (``OPENAI_BASE_URL`` may point at another OpenAI-compatible cloud service),
  ``anthropic``, ``mistral``, ``groq``, ``deepseek``, all through their
  OpenAI-compatible endpoints;
- any other OpenAI-compatible cloud service, without code changes:
  ``CUSTOM_PROVIDERS=together,fireworks`` plus ``TOGETHER_BASE_URL`` /
  ``TOGETHER_API_KEY`` (and optionally ``TOGETHER_CONTEXT``) per name;
- local, no key needed: ``ollama`` (``OLLAMA_BASE_URL``) and ``local``, any
  OpenAI-compatible server such as LM Studio, llama.cpp ``llama-server`` or
  vLLM (``LOCAL_LLM_BASE_URL``, optional ``LOCAL_LLM_API_KEY``).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List, Optional, Tuple

import kb.config  # noqa: F401  (loads .env)
from kb.config import loopback


@dataclass(frozen=True)
class Provider:
    name: str
    base_url_env: str
    default_base_url: str
    key_env: str = ''
    key_required: bool = True
    local: bool = False
    # How a thinking budget is requested: 'reasoning_effort' (OpenAI style),
    # 'reasoning' (OpenRouter {"effort": ...}) or '' (never sent).
    reasoning_param: str = ''
    # Its chat models are listed from GET /models (model_catalog.discover)
    # rather than curated in model_catalog.CATALOG.
    discover: bool = False
    label: str = ''

    @property
    def context(self) -> int:
        """Context window assumed for its discovered models (<NAME>_CONTEXT)."""
        try:
            return int(os.getenv(f'{self.name.upper()}_CONTEXT') or 128000)
        except ValueError:
            return 128000

    @property
    def base_url(self) -> str:
        return loopback(os.getenv(self.base_url_env) or self.default_base_url).rstrip('/')

    @property
    def openai_base_url(self) -> str:
        """Base URL of the OpenAI-compatible API (Ollama serves it under /v1)."""
        return f'{self.base_url}/v1' if self.name == 'ollama' else self.base_url

    @property
    def api_key(self) -> str:
        return os.getenv(self.key_env, '').strip() if self.key_env else ''


PROVIDERS = {
    'openrouter': Provider('openrouter', 'OPENROUTER_BASE_URL', 'https://openrouter.ai/api/v1',
                           'OPENROUTER_API_KEY', reasoning_param='reasoning'),
    'gemini': Provider('gemini', 'GEMINI_OPENAI_BASE_URL', 'https://generativelanguage.googleapis.com/v1beta/openai',
                       'GEMINI_API_KEY', reasoning_param='reasoning_effort'),
    'openai': Provider('openai', 'OPENAI_BASE_URL', 'https://api.openai.com/v1', 'OPENAI_API_KEY',
                       reasoning_param='reasoning_effort', discover=True, label='OpenAI'),
    'anthropic': Provider('anthropic', 'ANTHROPIC_BASE_URL', 'https://api.anthropic.com/v1', 'ANTHROPIC_API_KEY',
                          discover=True, label='Anthropic'),
    'mistral': Provider('mistral', 'MISTRAL_BASE_URL', 'https://api.mistral.ai/v1', 'MISTRAL_API_KEY',
                        discover=True, label='Mistral'),
    'groq': Provider('groq', 'GROQ_BASE_URL', 'https://api.groq.com/openai/v1', 'GROQ_API_KEY',
                     discover=True, label='Groq'),
    'deepseek': Provider('deepseek', 'DEEPSEEK_BASE_URL', 'https://api.deepseek.com/v1', 'DEEPSEEK_API_KEY',
                         discover=True, label='DeepSeek'),
    'ollama': Provider('ollama', 'OLLAMA_BASE_URL', 'http://127.0.0.1:11434', key_required=False, local=True),
    'local': Provider('local', 'LOCAL_LLM_BASE_URL', '', 'LOCAL_LLM_API_KEY', key_required=False, local=True),
}


def _custom_providers() -> None:
    """Providers named in CUSTOM_PROVIDERS (comma-separated): each needs
    <NAME>_BASE_URL and, unless <NAME>_KEY_REQUIRED=false, <NAME>_API_KEY."""
    import re

    for name in (os.getenv('CUSTOM_PROVIDERS') or '').split(','):
        name = name.strip().lower()
        if not name or name in PROVIDERS:
            continue
        if not re.fullmatch(r'[a-z][a-z0-9_]*', name):
            raise ValueError(f'CUSTOM_PROVIDERS: {name!r} is not a valid provider name (letters, digits, _).')
        prefix = name.upper()
        PROVIDERS[name] = Provider(name, f'{prefix}_BASE_URL', '', f'{prefix}_API_KEY',
                                   key_required=os.getenv(f'{prefix}_KEY_REQUIRED', 'true').lower() != 'false',
                                   discover=True, label=name.capitalize())


_custom_providers()
REMOTE_PROVIDERS = tuple(name for name, p in PROVIDERS.items() if not p.local)
LOCAL_PROVIDERS = tuple(name for name, p in PROVIDERS.items() if p.local)


def parse_model_ref(ref: str, default_provider: str = 'openrouter') -> Tuple[str, str]:
    """'gemini:gemini-3.8-flash' -> ('gemini', 'gemini-3.8-flash');
    'ollama:qwen3:8b' -> ('ollama', 'qwen3:8b')."""
    ref = (ref or '').strip()
    prefix, sep, rest = ref.partition(':')
    if sep and prefix in PROVIDERS:
        return prefix, rest
    if ref.startswith('gemini-'):
        return 'gemini', ref
    return default_provider, ref


def parse_model_list(value: str, default_provider: str = 'openrouter') -> List[Tuple[str, str]]:
    return [parse_model_ref(item, default_provider) for item in (value or '').split(',') if item.strip()]


def get_provider(name: str) -> Provider:
    if name not in PROVIDERS:
        raise ValueError(f'Unknown provider {name!r}; expected one of {sorted(PROVIDERS)}')
    return PROVIDERS[name]


def is_local(provider: str) -> bool:
    return provider in PROVIDERS and PROVIDERS[provider].local


def missing_setting(provider: str) -> Optional[str]:
    """The .env setting a provider still needs, or None when it is configured."""
    config = get_provider(provider)
    if not config.base_url:
        return config.base_url_env
    if config.key_required and not config.api_key:
        return config.key_env
    return None


def provider_credentials(provider: str) -> Tuple[str, str]:
    """(OpenAI-compatible base URL, API key or '') for a provider; raises
    when a required setting is missing."""
    config = get_provider(provider)
    missing = missing_setting(provider)
    if missing:
        raise ValueError(f"{missing} is not set in .env (needed for provider '{provider}').")
    return config.openai_base_url, config.api_key

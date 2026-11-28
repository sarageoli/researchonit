"""Chroma + embedding access shared by ingestion and retrieval.

One cached ``PersistentClient`` per directory, cosine-space collections, and
the embedding calls (batch for ingestion, LRU-cached for queries) for the
configured EMBED_PROVIDER: ``ollama`` (local bge-m3, default), ``gemini``,
``openai`` (OPENAI_EMBED_MODEL) or ``local`` (any OpenAI-compatible
``/embeddings`` server: LOCAL_EMBED_BASE_URL or LOCAL_LLM_BASE_URL, with
LOCAL_EMBED_MODEL).
"""

from __future__ import annotations

import math
import re
import os
import random
import threading
import time
from collections import deque
from functools import lru_cache
from pathlib import Path
from typing import Callable, Optional

import chromadb
import requests
import kb.config  # noqa: F401  (loads .env)
from kb.config import loopback

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# ollama (local bge-m3) | gemini | openai | local (OpenAI-compatible server)
EMBED_PROVIDER = os.getenv('EMBED_PROVIDER', 'ollama').strip().lower()
EMBED_MODEL = {
    'gemini': os.getenv('GEMINI_EMBED_MODEL', 'gemini-embedding-2'),
    'openai': os.getenv('OPENAI_EMBED_MODEL', 'text-embedding-3-small'),
    'local': os.getenv('LOCAL_EMBED_MODEL', ''),
}.get(EMBED_PROVIDER, os.getenv('MODEL_EMBEDDER_NAME', 'bge-m3'))
OPENAI_EMBED_BATCH_SIZE = int(os.getenv('OPENAI_EMBED_BATCH_SIZE', 64))
EMBED_DIMENSIONS = int(os.getenv('EMBED_DIMENSIONS', 768))
GEMINI_API_BASE = os.getenv('GEMINI_API_BASE', 'https://generativelanguage.googleapis.com/v1beta')
GEMINI_EMBED_BATCH_SIZE = int(os.getenv('GEMINI_EMBED_BATCH_SIZE', 100))
# Local Ollama embedding memory bounds (see ollama_embed_batch).
OLLAMA_EMBED_NUM_CTX = int(os.getenv('OLLAMA_EMBED_NUM_CTX', 2048))
OLLAMA_EMBED_LONG_NUM_CTX = int(os.getenv('OLLAMA_EMBED_LONG_NUM_CTX', 4096))
OLLAMA_EMBED_KEEP_ALIVE = os.getenv('OLLAMA_EMBED_KEEP_ALIVE', '2m')
# Free-tier pacing. Raise these if your AI Studio rate-limit page shows more
# headroom (the pacer also lowers the budget by itself on 429s).
GEMINI_EMBED_TPM = int(os.getenv('GEMINI_EMBED_TPM', 30000))
GEMINI_EMBED_RPM = int(os.getenv('GEMINI_EMBED_RPM', 100))
OLLAMA_EMBED_URL = loopback(os.getenv('OLLAMA_EMBED_URL', 'http://127.0.0.1:11434/api/embed'))
DEFAULT_BATCH_SIZE = int(os.getenv('DEFAULT_BATCH_SIZE', '8'))
DEFAULT_COLLECTION = os.getenv('DEFAULT_COLLECTION', 'scientific_chunks_v2')
DEFAULT_SUMMARY_COLLECTION = os.getenv('DEFAULT_SUMMARY_COLLECTION', 'document_summaries_v2')
DEFAULT_CHROMA_DIR = os.getenv('DEFAULT_CHROMA_DIR', 'vector_db/chroma')

_clients: dict[str, chromadb.ClientAPI] = {}
_clients_lock = threading.Lock()


def resolve_chroma_dir(chroma_dir: Optional[str | Path] = None) -> Path:
    """Relative paths are resolved against the project root, not the CWD."""
    path = Path(chroma_dir or DEFAULT_CHROMA_DIR).expanduser()
    return path if path.is_absolute() else (PROJECT_ROOT / path)


def get_client(chroma_dir: Optional[str | Path] = None) -> chromadb.ClientAPI:
    key = str(resolve_chroma_dir(chroma_dir))
    with _clients_lock:
        if key not in _clients:
            _clients[key] = chromadb.PersistentClient(path=key)
        return _clients[key]


def reset_client(chroma_dir: Optional[str | Path] = None) -> None:
    """Forget the cached client, so the next ``get_client`` re-opens the store
    and sees what another process (the ingestion CLI) wrote meanwhile."""
    from chromadb.api.client import SharedSystemClient

    with _clients_lock:
        _clients.pop(str(resolve_chroma_dir(chroma_dir)), None)
        SharedSystemClient.clear_system_cache()


def embedding_signature() -> str:
    """Identifies the vector space; stored on collections to prevent mixing."""
    if EMBED_PROVIDER in ('gemini', 'openai'):
        return f'{EMBED_PROVIDER}:{EMBED_MODEL}:{EMBED_DIMENSIONS}'
    if EMBED_PROVIDER == 'local':
        return f'local:{EMBED_MODEL}'
    return f'ollama:{EMBED_MODEL}'


def check_embedding_space(collection) -> None:
    # Collections created before embedding tagging were all built with bge-m3.
    stored = (collection.metadata or {}).get('embedding') or 'ollama:bge-m3'
    if stored != embedding_signature():
        raise ValueError(
            f"Collection '{collection.name}' was embedded with {stored} but EMBED_PROVIDER/model is now "
            f"{embedding_signature()}. Use a matching .env or rebuild with scripts.reindex into another collection."
        )


def get_collection(name: str, chroma_dir: Optional[str | Path] = None, create: bool = True):
    """Get (or create, in cosine space) a collection. Embeddings are always
    supplied by us, so no Chroma embedding function is attached."""
    client = get_client(chroma_dir)
    if not create:
        return client.get_collection(name=name)
    collection = client.get_or_create_collection(
        name=name,
        configuration={'hnsw': {'space': 'cosine'}},
        metadata={'embedding': embedding_signature()},
    )
    check_embedding_space(collection)
    return collection


def list_collections(chroma_dir: Optional[str | Path] = None) -> list[str]:
    return [c.name for c in get_client(chroma_dir).list_collections()]


# ----------------------------------------------------------------------
# Embeddings (Ollama)
# ----------------------------------------------------------------------


def normalize_vector(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0:
        return vector
    return [value / norm for value in vector]


def ollama_embed_batch(texts: list[str], model: str = EMBED_MODEL, ollama_url: Optional[str] = None) -> list[list[float]]:
    """Embed with a local Ollama model, memory-bounded.

    bge-m3's default 8192-token context reserves memory for every sequence in
    the batch; our chunks are <= ~700 tokens, so a 2048 context is enough and
    roughly quarters the footprint. Long texts (stored summaries) get the
    larger context. keep_alive frees the model shortly after the last call.
    """
    longest = max((len(t) for t in texts), default=0)
    num_ctx = OLLAMA_EMBED_NUM_CTX if longest <= OLLAMA_EMBED_NUM_CTX * 3 else OLLAMA_EMBED_LONG_NUM_CTX
    response = requests.post(
        loopback(ollama_url or OLLAMA_EMBED_URL),
        json={'model': model, 'input': texts, 'truncate': True,
              'keep_alive': OLLAMA_EMBED_KEEP_ALIVE, 'options': {'num_ctx': num_ctx}},
        timeout=300,
    )
    response.raise_for_status()
    payload = response.json()
    embeddings = payload.get('embeddings')
    if embeddings is None and 'embedding' in payload:
        embeddings = [payload['embedding']]
    if not isinstance(embeddings, list):
        raise ValueError('Ollama response does not contain embeddings.')
    return [[float(value) for value in embedding] for embedding in embeddings]


class TokenPacer:
    """Keeps Gemini embedding traffic under a tokens-per-minute budget.

    A 60 s sliding window of sent tokens decides when the next request may
    go, so requests flow steadily at the limit instead of bursting into 429s
    and sleeping out long retry delays. The budget adapts: it drops by 30%
    on every 429 and recovers by 10% after a run of successes, never above
    the configured maximum.
    """

    WINDOW = 60.0

    def __init__(self, tokens_per_minute: int, requests_per_minute: int, verbose: bool = True):
        self.max_budget = tokens_per_minute
        self.budget = tokens_per_minute
        self.min_interval = 60.0 / max(1, requests_per_minute)
        self.verbose = verbose
        self._sent: deque[tuple[float, int]] = deque()
        self._last = 0.0
        self._successes = 0

    def _used(self, now: float) -> int:
        while self._sent and now - self._sent[0][0] >= self.WINDOW:
            self._sent.popleft()
        return sum(tokens for _, tokens in self._sent)

    def acquire(self, tokens: int) -> None:
        while True:
            now = time.monotonic()
            wait = self._last + self.min_interval - now
            if self._sent and self._used(now) + tokens > self.budget:
                wait = max(wait, self._sent[0][0] + self.WINDOW - now + 0.05)
            if wait <= 0:
                break
            if self.verbose and wait > 5:
                print(f'    pacing: waiting {wait:.0f}s (budget {self.budget:,} tokens/min)', flush=True)
            time.sleep(wait)
        self._last = time.monotonic()
        self._sent.append((self._last, tokens))

    def success(self) -> None:
        self._successes += 1
        if self._successes >= 5 and self.budget < self.max_budget:
            self.budget = min(self.max_budget, int(self.budget * 1.1))
            self._successes = 0

    def rate_limited(self, retry_delay: float) -> None:
        self._successes = 0
        self.budget = max(self.max_budget // 10, int(self.budget * 0.7))
        if self.verbose:
            print(f'    rate limited: waiting {retry_delay:.0f}s, budget lowered to {self.budget:,} tokens/min', flush=True)


def estimate_tokens(text: str) -> int:
    # ~4 chars/token for English; 3.5 errs on the safe side for formulas/tables.
    return int(len(text) / 3.5) + 8


_pacer: Optional[TokenPacer] = None


def get_pacer() -> TokenPacer:
    global _pacer
    if _pacer is None:
        _pacer = TokenPacer(GEMINI_EMBED_TPM, GEMINI_EMBED_RPM)
    return _pacer


def _gemini2_prompt(text: str, task_type: str) -> str:
    """gemini-embedding-2 retrieval format: queries get a task prefix,
    documents a title/text structure (our chunk texts start with "Paper: <title>")."""
    if task_type == 'RETRIEVAL_QUERY':
        return f'task: search result | query: {text}'
    title = 'none'
    if text.startswith('Paper: '):
        first, _, rest = text.partition('\n')
        title, text = first[len('Paper: '):].strip() or 'none', rest.strip()
    return f'title: {title} | text: {text}'


def gemini_embed_batch(texts: list[str], task_type: str = 'RETRIEVAL_DOCUMENT', model: str = EMBED_MODEL,
                       max_retries: int = 8) -> list[list[float]]:
    """One batchEmbedContents call, paced by tokens/minute, with backoff."""
    from .providers import provider_credentials

    _base, api_key = provider_credentials('gemini')
    url = f"{GEMINI_API_BASE}/models/{model}:batchEmbedContents"
    legacy = model.startswith('gemini-embedding-001')
    requests_body = []
    for text in texts:
        item: dict = {'model': f'models/{model}', 'outputDimensionality': EMBED_DIMENSIONS}
        if legacy:  # embedding-001 takes a task type
            item['taskType'] = task_type
        else:       # embedding-2 takes the task as a text prefix
            text = _gemini2_prompt(text, task_type)
        item['content'] = {'parts': [{'text': text}]}
        requests_body.append(item)
    body = {'requests': requests_body}
    tokens = sum(estimate_tokens(r['content']['parts'][0]['text']) for r in requests_body)
    pacer = get_pacer()
    for attempt in range(max_retries + 1):
        pacer.acquire(tokens)
        response = requests.post(url, json=body, headers={'x-goog-api-key': api_key}, timeout=120)
        if response.status_code == 429 or response.status_code >= 500:
            if attempt == max_retries:
                break
            hint = re.search(r'"retryDelay"\s*:\s*"(\d+(?:\.\d+)?)s"', response.text or '')
            delay = float(hint.group(1)) + 1 if hint else min(60.0, 2 ** attempt * 3) + random.uniform(0, 1)
            if response.status_code == 429:
                pacer.rate_limited(delay)
            time.sleep(delay)
            continue
        if response.status_code >= 400:
            raise ValueError(f'Gemini embedding failed with HTTP {response.status_code}: {response.text[:400]}')
        pacer.success()
        return [[float(v) for v in item['values']] for item in response.json()['embeddings']]
    raise ValueError(f'Gemini embedding rate limit / server error after retries: {response.text[:400]}')


def openai_embed_batch(texts: list[str], model: str = EMBED_MODEL, provider: str = EMBED_PROVIDER,
                       max_retries: int = 6) -> list[list[float]]:
    """One ``/embeddings`` call on OpenAI or an OpenAI-compatible local server."""
    from .providers import provider_credentials

    if provider == 'local':
        base = loopback(os.getenv('LOCAL_EMBED_BASE_URL') or os.getenv('LOCAL_LLM_BASE_URL') or '').rstrip('/')
        if not base or not model:
            raise ValueError('EMBED_PROVIDER=local needs LOCAL_EMBED_BASE_URL (or LOCAL_LLM_BASE_URL) and LOCAL_EMBED_MODEL.')
        api_key = os.getenv('LOCAL_EMBED_API_KEY') or os.getenv('LOCAL_LLM_API_KEY', '')
    else:
        base, api_key = provider_credentials('openai')
    body: dict = {'model': model, 'input': texts}
    if provider == 'openai' and model.startswith('text-embedding-3'):
        body['dimensions'] = EMBED_DIMENSIONS
    headers = {'Authorization': f'Bearer {api_key}'} if api_key else {}
    for attempt in range(max_retries + 1):
        try:
            response = requests.post(f'{base}/embeddings', json=body, headers=headers, timeout=300)
        except requests.ConnectionError as exc:
            raise ValueError(f'Embedding server not reachable at {base}: {exc}') from exc
        if (response.status_code == 429 or response.status_code >= 500) and attempt < max_retries:
            time.sleep(min(60.0, 2 ** attempt * 2) + random.uniform(0, 1))
            continue
        if response.status_code >= 400:
            raise ValueError(f'{provider} embedding failed with HTTP {response.status_code}: {response.text[:400]}')
        data = sorted(response.json()['data'], key=lambda item: item.get('index', 0))
        return [[float(v) for v in item['embedding']] for item in data]
    raise ValueError(f'{provider} embedding: rate limit / server error after retries.')


def _token_batches(texts: list[str], max_items: int, max_tokens: int) -> list[list[str]]:
    """Split texts into requests of at most max_items texts and max_tokens tokens."""
    batches: list[list[str]] = []
    current: list[str] = []
    used = 0
    for text in texts:
        cost = estimate_tokens(text)
        if current and (len(current) >= max_items or used + cost > max_tokens):
            batches.append(current)
            current, used = [], 0
        current.append(text)
        used += cost
    if current:
        batches.append(current)
    return batches


def encode_embeddings(
    texts: list[str],
    batch_size: int = DEFAULT_BATCH_SIZE,
    model: str = EMBED_MODEL,
    ollama_url: Optional[str] = None,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> list[list[float]]:
    """Document embeddings (normalized) from the configured provider."""
    if EMBED_PROVIDER == 'gemini':
        # Requests of ~1/4 of the minute budget keep the flow steady.
        batches = _token_batches(texts, GEMINI_EMBED_BATCH_SIZE, max(1000, get_pacer().budget // 4))
    elif EMBED_PROVIDER == 'openai':
        batches = [texts[i:i + OPENAI_EMBED_BATCH_SIZE] for i in range(0, len(texts), OPENAI_EMBED_BATCH_SIZE)]
    else:
        batches = [texts[i:i + batch_size] for i in range(0, len(texts), batch_size)]
    embeddings: list[list[float]] = []
    for batch_index, batch in enumerate(batches, start=1):
        if EMBED_PROVIDER == 'gemini':
            embeddings.extend(gemini_embed_batch(batch, 'RETRIEVAL_DOCUMENT', model=model))
        elif EMBED_PROVIDER in ('openai', 'local'):
            embeddings.extend(openai_embed_batch(batch, model=model))
        else:
            embeddings.extend(ollama_embed_batch(batch, model=model, ollama_url=ollama_url))
        if progress_callback:
            progress_callback(batch_index, len(batches))
    if len(embeddings) != len(texts):
        raise ValueError(f'Embedding provider returned {len(embeddings)} embeddings for {len(texts)} texts.')
    return [normalize_vector(embedding) for embedding in embeddings]


@lru_cache(maxsize=512)
def _cached_query_embedding(query: str, model: str, ollama_url: str) -> tuple[float, ...]:
    if EMBED_PROVIDER == 'gemini':
        return tuple(normalize_vector(gemini_embed_batch([query], 'RETRIEVAL_QUERY', model=model)[0]))
    if EMBED_PROVIDER in ('openai', 'local'):
        return tuple(normalize_vector(openai_embed_batch([query], model=model)[0]))
    return tuple(normalize_vector(ollama_embed_batch([query], model=model, ollama_url=ollama_url)[0]))


def embed_query(query: str, model: Optional[str] = None, ollama_url: Optional[str] = None) -> list[float]:
    return list(_cached_query_embedding(query, model or EMBED_MODEL, ollama_url or OLLAMA_EMBED_URL))


def clear_query_cache() -> None:
    _cached_query_embedding.cache_clear()

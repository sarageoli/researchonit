"""Scientific RAG assistant over the paper knowledge base.

Pipelines
  chain (default): hybrid retrieval once -> one LLM call with numbered,
                   citable excerpts. Fast and rate-limit friendly.
  agent:           tool-calling agent (search_papers, read_paper,
                   search_chunks, list_papers) for exploratory / cross-paper
                   questions. Several LLM calls per question.

    uv run scripts/rag.py                         # interactive
    uv run scripts/rag.py --query "..." --pipeline agent
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import kb.config  # noqa: E402,F401  (loads .env)

from scripts import model_catalog, model_health  # noqa: E402
from scripts.chat_context_manager import ContextManager  # noqa: E402
from scripts.conversations import ConversationStore  # noqa: E402
from scripts.facets import FACET_LABELS, FACETS, PROFILE, ROLES  # noqa: E402
from scripts.inventory import detect as detect_inventory, detect_role, get_inventory, has_role, is_enumeration  # noqa: E402
from scripts.pipeline_log import Ansi, style  # noqa: E402
from scripts.providers import PROVIDERS, is_local, parse_model_list, parse_model_ref, provider_credentials  # noqa: E402
from scripts.retrieval import (  # noqa: E402
    Retriever,
    Source,
    format_context,
    get_retriever,
    iter_citations,
)
from scripts.vectorstore import DEFAULT_CHROMA_DIR, DEFAULT_COLLECTION, DEFAULT_SUMMARY_COLLECTION  # noqa: E402

PROMPT_DIR = ROOT_DIR / 'static' / 'prompts'
ANSWERS_DIR = ROOT_DIR / 'output' / 'answers'
CONTEXT_HISTORY_FILE = ROOT_DIR / 'logs' / 'cli_chat_history.json'
CONVERSATIONS_DIR = ROOT_DIR / 'logs' / 'conversations'

RAG_LLM_BACKEND = os.getenv('RAG_LLM_BACKEND', 'openrouter').strip().lower()
MODEL_NAME = os.getenv('MODEL_LLM', 'google/gemma-4-26b-a4b-it:free')
RAG_FALLBACK_MODELS = [m.strip() for m in os.getenv('RAG_FALLBACK_MODELS', '').split(',') if m.strip()]
TOP_K = int(os.getenv('RAG_TOP_K', 8))
HISTORY_TURNS = int(os.getenv('RAG_HISTORY_TURNS', 3))
# Grounded answers over given excerpts need little thinking; "low" keeps latency down.
RAG_REASONING_EFFORT = os.getenv('RAG_REASONING_EFFORT', 'low')
# Gemini counts thinking tokens against max_tokens; comparison answers with
# tables need room.
RAG_MAX_TOKENS = int(os.getenv('RAG_MAX_TOKENS', 8192))
# Context budgets (characters). Corpus-wide questions send retrieved whole
# sections up to RAG_CONTEXT_CHARS; questions scoped to specific papers get
# the FULL article text (all sections and tables) up to RAG_FULL_TEXT_CHARS
# (~160k chars is ~40k tokens, inside the 1M Gemini / 262k Nemotron windows).
# Both are lowered to what the answering model's context can hold
# (``context_budgets``): a local model then gets the most relevant whole
# sections instead.
RAG_CONTEXT_CHARS = int(os.getenv('RAG_CONTEXT_CHARS', 40000))
RAG_FULL_TEXT_CHARS = int(os.getenv('RAG_FULL_TEXT_CHARS', 160000))
RAG_PROMPT_OVERHEAD_TOKENS = 2500  # instructions, history and question
LOCAL_LLM_TIMEOUT = float(os.getenv('LOCAL_LLM_TIMEOUT', 1800))
OLLAMA_THINK = os.getenv('OLLAMA_THINK', 'false').strip().lower()
# Remote answering models: seconds without a reply before the next model is
# tried (an overloaded model often accepts a request and never answers it).
RAG_REQUEST_TIMEOUT = float(os.getenv('RAG_REQUEST_TIMEOUT', 60))
# Streamed answers: a remote model that has not started answering after this
# many seconds is left for the next one (local models may still be loading).
RAG_FIRST_TOKEN_TIMEOUT = float(os.getenv('RAG_FIRST_TOKEN_TIMEOUT', 25))
# Agent: graph steps per question (one model call or one round of tool calls
# each). When it runs out, the answer is written from the evidence gathered.
RAG_AGENT_MAX_STEPS = int(os.getenv('RAG_AGENT_MAX_STEPS', 16))


def context_budgets(model_ref: str) -> tuple[int, int]:
    """(context_chars, full_text_chars) for the model that will answer."""
    fits, _ = model_catalog.budget(model_ref, RAG_MAX_TOKENS, RAG_PROMPT_OVERHEAD_TOKENS)
    return min(RAG_CONTEXT_CHARS, fits), min(RAG_FULL_TEXT_CHARS, fits)

# The inventory categories come from the profile (KB_PROFILE).
SYSTEM_PROMPT = (PROMPT_DIR / 'rag_agent.txt').read_text(encoding='utf-8').replace(
    '{inventory_categories}', PROFILE.categories_text())
INVENTORY_TOOL_DOC = (
    f'COMPLETE corpus inventory for one category: {PROFILE.categories_text()}.\n'
    'Every entry across all papers, with the numbered papers (cite as [n]) that use it and how.\n'
    '`filter` optionally keeps entries whose name or paper title contains that text.\n'
    f'`role` optionally keeps only papers with that role ({PROFILE.roles_text()}), '
    'e.g. the first role of a category for papers that introduce or propose an item.')
CHAIN_PROMPT_TEMPLATE = (PROMPT_DIR / 'rag_stream.txt').read_text(encoding='utf-8')
INVENTORY_PROMPT_TEMPLATE = (PROMPT_DIR / 'rag_inventory.txt').read_text(encoding='utf-8')
# "List all papers on X"-style questions without an inventory category: one
# passage from each of many papers instead of several from a few.
BROAD_K = int(os.getenv('RAG_BROAD_K', 30))
BROAD_NOTE = (
    '\n\nNote: the question asks for a complete list, but these passages are only the best-matching sample '
    '(one passage per paper, at most {k} papers), not the whole corpus. Answer from them and say plainly that '
    'the list may be incomplete.'
)


# ----------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------


_REFS: Dict[int, str] = {}  # id(chat model) -> "provider:model", for model_health


def _chat_model(provider: str, model: str, verbose: bool = False):
    """Ollama natively (so num_ctx is the model's real window); Gemini natively
    (its tool calls carry thought signatures that must be sent back, which the
    OpenAI-compatible client drops: every agent turn after the first failed
    with HTTP 400); every other provider through its OpenAI-compatible API."""
    window = model_catalog.context_window(f'{provider}:{model}')
    _, max_tokens = model_catalog.budget(f'{provider}:{model}', RAG_MAX_TOKENS, RAG_PROMPT_OVERHEAD_TOKENS)
    if provider == 'ollama':
        from langchain_ollama import ChatOllama

        extra = {'reasoning': OLLAMA_THINK == 'true'} if OLLAMA_THINK in ('true', 'false') else {}
        chat = ChatOllama(model=model, base_url=PROVIDERS['ollama'].base_url, temperature=0.1, num_ctx=window,
                          num_predict=max_tokens, verbose=verbose, **extra)
    elif provider == 'gemini':
        from langchain_google_genai import ChatGoogleGenerativeAI

        _, api_key = provider_credentials(provider)
        extra = {'reasoning_effort': RAG_REASONING_EFFORT} if RAG_REASONING_EFFORT else {}
        # Gemini 3 models use fixed sampling: no temperature. One retry, then the next model.
        chat = ChatGoogleGenerativeAI(model=model, google_api_key=api_key, max_output_tokens=max_tokens,
                                      timeout=RAG_REQUEST_TIMEOUT, max_retries=1, **extra)
    else:
        from langchain_openai import ChatOpenAI

        base_url, api_key = provider_credentials(provider)
        chat = ChatOpenAI(
            model=model, api_key=api_key or 'not-needed', base_url=base_url, temperature=0.1,  # type: ignore[arg-type]
            # Few client retries: on quota errors we'd rather hand over to the next
            # fallback model quickly than back off for a minute on an exhausted one.
            max_tokens=max_tokens, max_retries=1,
            timeout=LOCAL_LLM_TIMEOUT if is_local(provider) else RAG_REQUEST_TIMEOUT,
        )
    _REFS[id(chat)] = f'{provider}:{model}'
    return chat


def build_chat_model(backend: Optional[str] = None, model: Optional[str] = None, verbose: bool = False):
    """Answering model for ``backend`` (openrouter | gemini | openai | ollama | local).

    ``model`` may be prefixed ("gemini:gemini-3.8-flash"). RAG_FALLBACK_MODELS
    (any provider) are attached with ``with_fallbacks`` so a rate-limited
    primary model hands over to the next one; fallbacks without an API key
    are skipped.
    """
    provider, name = parse_model_ref(model or MODEL_NAME, (backend or RAG_LLM_BACKEND).lower())
    primary = _chat_model(provider, name, verbose)
    fallbacks = []
    for fb_provider, fb_model in parse_model_list(','.join(RAG_FALLBACK_MODELS), provider):
        if (fb_provider, fb_model) == (provider, name):
            continue
        try:
            fallbacks.append(_chat_model(fb_provider, fb_model, verbose))
        except ValueError:
            continue
    return primary.with_fallbacks(fallbacks) if fallbacks else primary


def _primary(model):
    """The underlying chat model (agents need ``bind_tools``)."""
    return getattr(model, 'runnable', model)


def _model_name(model) -> str:
    return str(getattr(model, 'model_name', None) or getattr(model, 'model', '') or '')


def _same_model(reported: str, selected: str) -> bool:
    """Providers echo model ids slightly differently ('models/' prefix, no ':free')."""
    def norm(name: str) -> str:
        return name.lower().removeprefix('models/').split(':')[0]
    a, b = norm(reported), norm(selected)
    return not a or not b or a == b or a.startswith(b) or b.startswith(a)


def _candidates(model) -> list:
    """Primary model followed by its fallbacks, as plain chat models; the ones
    that failed in the last minutes (model_health) are moved to the end."""
    candidates = [_primary(model), *getattr(model, 'fallbacks', [])]
    return sorted(candidates, key=lambda c: bool(model_health.cooling(_ref_of(c))))


def _ref_of(candidate) -> str:
    return _REFS.get(id(candidate)) or _model_name(candidate)


def _usable(candidates: list):
    """(index, candidate) pairs to try: cooling-down models are skipped unless
    nothing else is left."""
    for index, candidate in enumerate(candidates):
        if model_health.cooling(_ref_of(candidate)) and index < len(candidates) - 1:
            continue
        yield index, candidate


_ODD_CITATION = re.compile(r'[【［]\s*(\d+(?:\s*[,;，、–-]\s*\d+)*)\s*(?:†[^】］]*)?[】］]')


def normalize_citations(text: str) -> str:
    """Citations some models write as 【3】, 【3†L10-L20】 or ［3］ -> [3], so
    they link to their sources like every other answer."""
    return _ODD_CITATION.sub(lambda m: f'[{m.group(1)}]', text or '')


def strip_think_tags(text: str) -> str:
    return re.sub(r'<think>.*?</think>', '', text or '', flags=re.DOTALL).strip()


def _text_of(message: Any) -> str:
    content = getattr(message, 'content', message)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return ''.join(b.get('text', '') if isinstance(b, dict) else str(b) for b in content)
    return ''


# ----------------------------------------------------------------------
# Answers
# ----------------------------------------------------------------------


@dataclass
class RagAnswer:
    question: str
    answer: str
    sources: List[Source] = field(default_factory=list)
    retrieval_query: str = ''
    pipeline: str = 'chain'
    model: str = ''
    fallback: bool = False  # answered by a fallback model, not the selected one
    route: str = 'retrieval'  # retrieval | broad (sampled enumeration) | inventory (exhaustive)
    facet: str = ''
    role: str = ''  # inventory answers filtered by role, e.g. papers that introduced a benchmark

    @property
    def cited(self) -> List[Source]:
        numbers = set(iter_citations(self.answer))
        return [s for s in self.sources if s.n in numbers]

    @property
    def invalid_citations(self) -> List[int]:
        valid = {s.n for s in self.sources}
        return sorted({n for n in iter_citations(self.answer) if n not in valid})

    def to_dict(self) -> Dict[str, Any]:
        return {
            'question': self.question,
            'answer': self.answer,
            'pipeline': self.pipeline,
            'model': self.model,
            'fallback': self.fallback,
            'route': self.route,
            'facet': self.facet,
            'role': self.role,
            'retrieval_query': self.retrieval_query,
            'sources': [s.to_dict() for s in self.cited],
            'retrieved': [s.to_dict() for s in self.sources],
            'invalid_citations': self.invalid_citations,
        }


_ANAPHORA = re.compile(r'\b(it|its|they|them|their|this|that|these|those|same|above|previous|former|latter|both)\b', re.I)


def build_retrieval_query(question: str, history: List[Dict[str, str]]) -> str:
    """Make follow-ups retrievable without an extra LLM call: short or
    anaphoric questions are prefixed with the previous user question."""
    previous = next((m['content'] for m in reversed(history) if m.get('role') == 'user'), '')
    if previous and (len(question.split()) <= 12 or _ANAPHORA.search(question)):
        return f'{previous} {question}'
    return question


def _history_messages(history: List[Dict[str, str]], turns: int = HISTORY_TURNS) -> List[Dict[str, str]]:
    trimmed = []
    for message in history[-2 * turns:]:
        content = message.get('content', '')
        if message.get('role') == 'assistant':
            content = content.split('\nReferences\n', 1)[0][:2500]
        trimmed.append({'role': message['role'], 'content': content})
    return trimmed


_CLEAN_END = re.compile(r'[.!?:;)\]}"*`|’”]\s*$')


def _ends_cleanly(text: str) -> bool:
    """True when an answer ends like finished prose, a list item, a table row,
    a citation or a code block (not mid-sentence)."""
    tail = text.rstrip()
    if not tail:
        return False
    last_line = tail.splitlines()[-1].strip()
    return bool(_CLEAN_END.search(tail)) or last_line.startswith(('|', '- ', '* ', '#')) or last_line[:1].isdigit() and len(last_line) < 4


def answer_chain(
    question: str,
    history: List[Dict[str, str]],
    retriever: Retriever,
    model,
    k: int = TOP_K,
    filters: Optional[Dict[str, Any]] = None,
    hybrid: bool = True,
    context_chars: int = RAG_CONTEXT_CHARS,
    full_text_chars: int = RAG_FULL_TEXT_CHARS,
    on_token: Optional[Callable[[str], None]] = None,
) -> RagAnswer:
    retrieval_query = build_retrieval_query(question, history)
    scoped = (filters or {}).get('doc_ids')
    route = 'retrieval'
    if scoped:
        # Paper-scoped: ground the answer in the full article(s), not fragments.
        sources = retriever.full_text_context(retrieval_query, scoped, full_text_chars, hybrid=hybrid)
        context_chars = full_text_chars
    elif is_enumeration(question):
        # "List all ..." without an inventory category: breadth over depth.
        sources = retriever.search(retrieval_query, k=max(k, BROAD_K), filters=filters, hybrid=hybrid, per_paper=1)
        route = 'broad'
    else:
        sources = retriever.search(retrieval_query, k=k, filters=filters, hybrid=hybrid, expand=True)
    if not sources:
        return RagAnswer(question, 'No relevant excerpts were found in the corpus for this question.', [], retrieval_query, 'chain')
    system = CHAIN_PROMPT_TEMPLATE.format(context=format_context(sources, max_chars=context_chars))
    if route == 'broad':
        system += BROAD_NOTE.format(k=len(sources))
    messages = [{'role': 'system', 'content': system}, *_history_messages(history), {'role': 'user', 'content': question}]
    answer, answered_by = _stream_answer(model, messages, {s.n for s in sources}, on_token)
    return RagAnswer(question, answer, sources, retrieval_query, 'chain', model=answered_by, route=route)


class _NoAnswer(Exception):
    """The model failed before sending any text: try the next one."""


def _first_chunk_within(chunks, seconds: float):
    """Yield from ``chunks`` (read in a thread); TimeoutError when the first
    chunk takes longer than ``seconds``. Later chunks may take their time."""
    import queue
    import threading

    box: 'queue.Queue' = queue.Queue()
    done = object()

    def pump():
        try:
            for chunk in chunks:
                box.put(chunk)
        except BaseException as exc:  # handed to the reader
            box.put(exc)
        box.put(done)

    threading.Thread(target=pump, daemon=True, name='answer-stream').start()
    first = True
    while True:
        try:
            item = box.get(timeout=seconds if first else None)
        except queue.Empty:
            raise TimeoutError(f'no answer within {seconds:.0f} s') from None
        first = False
        if item is done:
            return
        if isinstance(item, BaseException):
            raise item
        yield item


def _stream_answer(model, messages: List[Dict[str, str]], valid: set,
                   on_token: Optional[Callable[[str], None]] = None) -> tuple[str, str]:
    """Stream one answer from the first model that responds (the selected one,
    then its fallbacks; models that just failed are tried last). Returns
    (answer, model name)."""
    candidates = _candidates(model)
    error: Optional[Exception] = None
    for index, candidate in _usable(candidates):
        try:
            return _stream_one(candidate, messages, valid, on_token)
        except _NoAnswer as exc:
            error = exc.__cause__ or exc
            model_health.cool(_ref_of(candidate), f'{type(error).__name__}: {str(error)[:120]}')
            print(style(f'[{_ref_of(candidate)} unavailable ({type(error).__name__}); trying the next model]', Ansi.YELLOW))
    raise error or ValueError('No answering model is available.')


def _stream_one(model, messages: List[Dict[str, str]], valid: set,
                on_token: Optional[Callable[[str], None]] = None) -> tuple[str, str]:
    """Stream one answer from one model; retry once if the provider cuts it off."""
    answer = ''
    answered_by = ''
    for attempt in range(2):
        pieces: List[str] = []
        finish_reason = None
        stream = model.stream(messages)
        if not is_local(_ref_of(model).split(':', 1)[0]):
            stream = _first_chunk_within(stream, RAG_FIRST_TOKEN_TIMEOUT)
        try:
            for chunk in stream:
                metadata = getattr(chunk, 'response_metadata', None) or {}
                finish_reason = metadata.get('finish_reason') or finish_reason
                answered_by = metadata.get('model_name') or answered_by
                text = _text_of(chunk)
                if text:
                    pieces.append(text)
                    if on_token:
                        on_token(text)
        except Exception as exc:
            if not pieces and attempt == 0:
                raise _NoAnswer() from exc  # nothing shown yet: hand over to the next model
            if attempt == 1:
                raise
            if on_token:
                on_token('\n\n[stream interrupted by the provider; retrying]\n\n')
            continue
        answer = strip_think_tags(''.join(pieces))
        # Providers sometimes close the stream early without an error. Signs:
        # a short answer with no valid citation, or text stopping mid-sentence.
        cut_off = (len(answer) < 400 and not (set(iter_citations(answer)) & valid)) or not _ends_cleanly(answer)
        if attempt == 0 and cut_off:
            if on_token:
                on_token('\n\n[answer looks incomplete; retrying]\n\n')
            continue
        if finish_reason == 'length':
            note = '\n\n[answer truncated: raise RAG_MAX_TOKENS]'
        elif cut_off:
            note = '\n\n[the model stopped mid-answer; try again]'
        else:
            note = ''
        if note:
            answer += note
            if on_token:
                on_token(note)
        break
    return answer, answered_by or _ref_of(model).split(':', 1)[-1]


# ----------------------------------------------------------------------
# Inventory answers (exhaustive "list all X")
# ----------------------------------------------------------------------


def inventory_sources(rows: List[Dict[str, Any]], facet: str, retriever: Optional[Retriever] = None,
                      registry: Optional['SourceRegistry'] = None, compact: bool = False,
                      by_paper: bool = False) -> tuple[List[Source], List[str]]:
    """One citable source per paper (its evidence for every entry) and one
    inventory line per entry citing those papers (``by_paper``: one line per
    paper listing its entries)."""
    by_doc: Dict[str, Source] = {}
    order: List[Source] = []
    evidence: Dict[str, List[str]] = {}
    for entry in rows:
        for paper in entry['papers']:
            if paper['doc_id'] not in by_doc:
                lookup = getattr(retriever, 'paper_meta', None)
                meta = lookup(paper['doc_id']) if lookup else {}
                source = Source(doc_id=paper['doc_id'], title=paper['title'], text='', year=paper.get('year'),
                                section=f'Inventory · {FACET_LABELS[facet]}', type='inventory',
                                record_id=f"inventory::{facet}::{paper['doc_id']}",
                                pdf_path=(meta or {}).get('pdf_path', ''))
                if registry is not None:
                    source = registry.add(source)
                else:
                    source.n = len(order) + 1
                by_doc[paper['doc_id']] = source
                order.append(source)
                evidence[paper['doc_id']] = []
            where = f" ({paper['section']})" if paper.get('section') and not compact else ''
            quote = '' if compact else f': "{paper["evidence"]}"'
            check = paper.get('check', 'quote' if paper.get('verified', True) else 'none')
            flag = {'none': ' (UNVERIFIED: quote not found verbatim in the paper)',
                    'scan': ' (passing mention found by a name scan)'}.get(check, '')
            roles = '/'.join(paper.get('roles') or [paper['role']])
            evidence[paper['doc_id']].append(f"- {paper['name']} [{roles}]{flag}{where}{quote}")
    for doc_id, source in by_doc.items():
        source.text = '\n'.join(evidence[doc_id])
    lines = []
    if by_paper:
        # Role questions are about papers: one line per paper with its items.
        for source in order:
            items = [(e['name'], p) for e in rows for p in e['papers'] if p['doc_id'] == source.doc_id]
            names = '; '.join(f"{name}{'' if p.get('verified', True) else ' (unverified)'}" for name, p in items)
            lines.append(f"- [{source.n}] {source.title} ({source.year or 'n.d.'}): {names}")
        return order, lines
    for entry in rows:
        aliases = f" (also: {', '.join(entry['aliases'])})" if entry['aliases'] else ''
        cited = ', '.join(f"[{by_doc[p['doc_id']].n}] {'/'.join(p.get('roles') or [p['role']])}" for p in entry['papers'])
        lines.append(f"- {entry['name']}{aliases} — {entry['count']} paper(s): {cited}")
    return order, lines


def answer_inventory(
    question: str,
    facet: str,
    history: List[Dict[str, str]],
    retriever: Optional[Retriever],
    model,
    filters: Optional[Dict[str, Any]] = None,
    context_chars: int = RAG_CONTEXT_CHARS,
    on_token: Optional[Callable[[str], None]] = None,
    role: Optional[str] = None,
) -> RagAnswer:
    """Answer from the COMPLETE inventory of one facet (all papers), not
    from retrieved samples. Evidence quotes are dropped before entries when
    the context budget is tight, so no entry is ever left out.

    With ``role`` ("which papers introduce a benchmark?") the inventory is
    filtered to that role before the model sees it and answered per paper;
    unverified items are then kept but flagged, since a paraphrased quote does
    not make the role wrong."""
    inventory = get_inventory()
    doc_ids = (filters or {}).get('doc_ids')
    rows = inventory.entries(facet, doc_ids=doc_ids, verified_only=not role)
    if role:
        rows = [{**e, 'papers': [p for p in e['papers'] if has_role(p, role)]} for e in rows]
        rows = [{**e, 'count': len({p['doc_id'] for p in e['papers']})} for e in rows if e['papers']]
    coverage = inventory.coverage()
    coverage_line = f"Based on {coverage['extracted']}/{coverage['total']} papers in the corpus inventory" + (
        f" ({len(coverage['missing'])} not yet extracted)." if coverage['missing'] else '.')
    if doc_ids:
        coverage_line = f'Based on the inventory of the {len(doc_ids)} selected paper(s).'
    if not rows:
        what = f'{FACET_LABELS[facet].lower()} with role "{role}"' if role else FACET_LABELS[facet].lower()
        return RagAnswer(question, f'The inventory has no {what} for this selection. {coverage_line}',
                         [], question, 'chain', route='inventory', facet=facet, role=role or '')
    sources, lines = inventory_sources(rows, facet, retriever, by_paper=bool(role))
    context = format_context(sources, max_chars=10 ** 9)
    if len(context) + sum(len(line) for line in lines) > context_chars:
        sources, lines = inventory_sources(rows, facet, retriever, compact=True, by_paper=bool(role))
        context = format_context(sources, max_chars=10 ** 9)
    focus = ''
    if role:
        unverified = sum(not p.get('verified', True) for e in rows for p in e['papers'])
        focus = (f'\nThis question is about PAPERS: the inventory below is already filtered to the {len(sources)} papers '
                 f'whose role for {FACET_LABELS[facet].lower()} is "{role}", one line per paper. List EVERY one of them '
                 f'(say "{len(sources)} papers") with what each {role}, citing it.'
                 + (f' {unverified} item(s) are marked (unverified): their quote was not found verbatim in the paper. '
                    'Keep them in the list but flag them so the user can check the paper.' if unverified else '') + '\n')
    system = INVENTORY_PROMPT_TEMPLATE.format(
        domain=PROFILE.domain,
        facet_label=FACET_LABELS[facet] + (f' (role: {role})' if role else ''),
        entry_count=len(sources) if role else len(rows), focus=focus,
        roles=' / '.join(ROLES[facet]) + ' / mentioned (only named in the text, found by a scan)',
        coverage=f"{coverage['extracted']} of {coverage['total']} papers", coverage_line=coverage_line,
        inventory='\n'.join(lines), context=context)
    messages = [{'role': 'system', 'content': system}, *_history_messages(history), {'role': 'user', 'content': question}]
    answer, answered_by = _stream_answer(model, messages, {s.n for s in sources}, on_token)
    return RagAnswer(question, answer, sources, question, 'chain', model=answered_by, route='inventory',
                     facet=facet, role=role or '')


class SourceRegistry:
    """Stable [n] numbering across several agent tool calls."""

    def __init__(self):
        self.sources: List[Source] = []
        self._by_key: Dict[str, Source] = {}

    def add(self, source: Source) -> Source:
        key = source.record_id or f'{source.doc_id}::{source.section}'
        if key not in self._by_key:
            source.n = len(self.sources) + 1
            self._by_key[key] = source
            self.sources.append(source)
        return self._by_key[key]


def build_agent_tools(retriever: Retriever, registry: SourceRegistry, filters: Optional[Dict[str, Any]], k: int, hybrid: bool):
    import functools

    from langchain.tools import tool as make_tool

    def tool(func):
        """A tool whose failures are reported to the model as text: an error in
        a tool must not count as a failure of the model (and switch models)."""
        @functools.wraps(func)
        def safe(*args, **kwargs):
            try:
                return func(*args, **kwargs)
            except Exception as exc:
                return f'Tool error ({type(exc).__name__}: {str(exc)[:200]}). Try another tool or answer from what you have.'
        return make_tool(safe)

    @tool
    def search_chunks(query: str, paper: str = '') -> str:
        """Search evidence excerpts in the corpus. Optionally restrict to one paper (doc_id or title fragment).
        Returns numbered excerpts to cite as [n]."""
        local = dict(filters or {})
        if paper:
            doc_ids = retriever.resolve_papers(paper)
            if not doc_ids:
                return f'No paper matches "{paper}". Use list_papers or search_papers.'
            local['doc_ids'] = doc_ids
        hits = [registry.add(s) for s in retriever.search(query, k=k, filters=local, hybrid=hybrid, expand=True)]
        return format_context(hits, max_chars=12000) if hits else 'No matching excerpts.'

    @tool
    def search_papers(query: str) -> str:
        """Find which papers in the corpus are most relevant to a topic. Returns doc_id, title, year and a one-line gist."""
        hits = retriever.search_papers(query, k=10)
        return '\n'.join(f'- {h.doc_id}: {h.title} ({h.year or "n.d."}) — {h.gist[:250]}' for h in hits) or 'No papers found.'

    @tool
    def read_paper(paper: str, section: str = '') -> str:
        """Read the full text of one paper (doc_id or title fragment). Without `section`, returns the
        paper's outline plus its abstract; with `section` (a heading or part of it, e.g. "4.3" or
        "Evaluation"), returns those sections and their tables in full. Passages are numbered to cite as [n]."""
        doc_ids = retriever.resolve_papers(paper)
        if not doc_ids:
            return f'No paper matches "{paper}". Use list_papers or search_papers.'
        units = retriever.paper_sections(doc_ids[0])
        if not units:
            return f'No article text available for "{paper}".'
        if not section:
            abstract = [registry.add(Source(**vars(u))) for u in units if u.section_role == 'abstract'][:1]
            head = f'{units[0].title} ({units[0].year or "n.d."}) - outline:\n{retriever.paper_outline(doc_ids[0])}'
            return head + ('\n\n' + format_context(abstract) if abstract else '')
        needle = section.lower()
        chosen = [u for u in units if needle in u.section.lower()]
        if not chosen:
            return f'No section matching "{section}". Outline:\n{retriever.paper_outline(doc_ids[0])}'
        return format_context([registry.add(Source(**vars(u))) for u in chosen], max_chars=30000)

    @tool
    def list_papers() -> str:
        """List every paper in the corpus (doc_id, title, year)."""
        return '\n'.join(f"- {p['doc_id']}: {p['title']} ({p.get('year') or 'n.d.'})" for p in retriever.list_papers())

    def list_inventory(facet: str, filter: str = '', role: str = '') -> str:
        key = facet.strip().lower()
        facet = key if key in FACETS else next(  # "defence" -> defenses, "Benchmarks & datasets" -> benchmarks
            (f for f in FACETS if key and (f.startswith(key.rstrip('s')[:5]) or FACET_LABELS[f].lower() == key)), key)
        if facet not in FACETS:
            return f'Unknown category "{facet}". Use one of: {", ".join(FACETS)}.'
        rows = get_inventory().entries(facet, query=filter, doc_ids=(filters or {}).get('doc_ids'), verified_only=not role)
        if role:
            rows = [{**e, 'papers': [p for p in e['papers'] if has_role(p, role)]} for e in rows]
            rows = [{**e, 'count': len({p['doc_id'] for p in e['papers']})} for e in rows if e['papers']]
        if not rows:
            return 'No entries.'
        sources, lines = inventory_sources(rows, facet, retriever, registry=registry, compact=True)
        coverage = get_inventory().coverage()
        return (f"{len(rows)} {facet} (from {coverage['extracted']}/{coverage['total']} papers):\n" + '\n'.join(lines)
                + '\n\nPapers:\n' + '\n'.join(f'[{s.n}] {s.citation()}' for s in sources))

    list_inventory.__doc__ = INVENTORY_TOOL_DOC  # the tool description names the profile's categories
    return [search_chunks, search_papers, read_paper, list_papers, tool(list_inventory)]


def answer_agent(
    question: str,
    history: List[Dict[str, str]],
    retriever: Retriever,
    model,
    k: int = 6,
    filters: Optional[Dict[str, Any]] = None,
    hybrid: bool = True,
    verbose: bool = False,
) -> RagAnswer:
    from langchain.agents import create_agent
    from langgraph.errors import GraphRecursionError

    # Agents need a tool-calling model, so ``with_fallbacks`` cannot wrap them:
    # try the primary, then each fallback model, until one completes. A model
    # that fails is skipped for a while (model_health), also by later questions.
    candidates = _candidates(model)
    candidate = candidates[0]
    messages: list = []
    error: Optional[Exception] = None
    exhausted = False
    for index, candidate in _usable(candidates):
        registry = SourceRegistry()
        agent = create_agent(model=candidate, tools=build_agent_tools(retriever, registry, filters, k, hybrid),
                             system_prompt=SYSTEM_PROMPT)
        messages = []
        try:
            # Streamed state, so the evidence gathered so far survives the step limit.
            for state in agent.stream(
                {'messages': [*_history_messages(history), {'role': 'user', 'content': question}]},
                config={'recursion_limit': RAG_AGENT_MAX_STEPS, 'run_name': 'Scientific-RAG-agent'},
                stream_mode='values',
            ):
                messages = state.get('messages', []) if isinstance(state, dict) else getattr(state, 'messages', [])
            error = None
            break
        except GraphRecursionError:
            exhausted = True  # the model worked but kept searching: answer from what it found
            error = None
            break
        except Exception as exc:
            error = exc
            model_health.cool(_ref_of(candidate), f'{type(exc).__name__}: {str(exc)[:120]}')
            print(style(f'[{_ref_of(candidate)} unavailable ({type(exc).__name__}: {str(exc)[:160]}); '
                        'trying the next model]', Ansi.YELLOW))
    if error is not None:
        raise error
    if verbose:
        for message in messages:
            for call in getattr(message, 'tool_calls', None) or []:
                print(style(f"[tool] {call.get('name')}({call.get('args')})", Ansi.MAGENTA))
    final = strip_think_tags(_text_of(messages[-1])) if messages and not exhausted else ''
    if exhausted or not final or getattr(messages[-1], 'tool_calls', None):
        final = _final_from_evidence(candidate, question, history, registry.sources)
    return RagAnswer(question, final, registry.sources, question, 'agent', model=_ref_of(candidate).split(':', 1)[-1])


def _final_from_evidence(model, question: str, history: List[Dict[str, str]], sources: List[Source]) -> str:
    """The agent stopped before writing its answer (step limit): one plain call
    answers from every passage its tools returned, numbered as they were."""
    if not sources:
        return 'The search did not find relevant passages in the corpus for this question.'
    context_chars, _ = context_budgets(_ref_of(model))
    system = CHAIN_PROMPT_TEMPLATE.format(context=format_context(sources, max_chars=context_chars))
    reply = model.invoke([{'role': 'system', 'content': system}, *_history_messages(history),
                          {'role': 'user', 'content': question}])
    return strip_think_tags(_text_of(reply))


def answer_question(
    question: str,
    history: Optional[List[Dict[str, str]]] = None,
    pipeline: str = 'chain',
    retriever: Optional[Retriever] = None,
    model=None,
    backend: Optional[str] = None,
    k: int = TOP_K,
    filters: Optional[Dict[str, Any]] = None,
    hybrid: bool = True,
    on_token: Optional[Callable[[str], None]] = None,
    verbose: bool = False,
) -> RagAnswer:
    """Single entry point used by the CLI and the web UI."""
    backend = (backend or RAG_LLM_BACKEND).lower()
    retriever = retriever or get_retriever()
    model = model or build_chat_model(backend)
    history = history or []
    context_chars, full_text_chars = context_budgets(f'{backend}:{_model_name(_primary(model))}')
    facet = detect_inventory(question, scoped=bool((filters or {}).get('doc_ids'))) if pipeline != 'agent' else None
    if facet and not get_inventory().coverage()['extracted']:
        facet = None  # no facets extracted yet: fall back to retrieval
    if facet:
        result = answer_inventory(question, facet, history, retriever, model, filters=filters,
                                  context_chars=context_chars, on_token=on_token,
                                  role=detect_role(question, facet))
    elif pipeline == 'agent':
        result = answer_agent(question, history, retriever, model, k=min(k, 6), filters=filters, hybrid=hybrid, verbose=verbose)
    else:
        result = answer_chain(question, history, retriever, model, k=k, filters=filters, hybrid=hybrid,
                              context_chars=context_chars, full_text_chars=full_text_chars, on_token=on_token)
    selected = _model_name(_primary(model))
    result.fallback = not _same_model(result.model, selected)
    result.model = result.model or selected
    result.answer = normalize_citations(result.answer)
    return result


# ----------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------

HELP = ("""Commands:
  /papers                    list papers in the corpus
  /find <topic>              rank papers for a topic
  /summary <paper> [kind]    show a generated summary (browsing only; answers use full text)
  /sources                   full text of the last answer's sources
  /inventory <facet> [text]  complete list: {categories}
  /filter key=value ...      paper=<name> year_min=2024 year_max=2025 role=body|appendix  (/filter clear)
  /k <n>                     number of excerpts per answer
  /pipeline chain|agent      switch pipeline
  /export                    save the last answer + references to output/answers/
  /clear                     clear conversation history
  /exit                      quit""").replace('{categories}', ' | '.join(FACETS))


def configure_langsmith(enabled: bool) -> bool:
    api_key = os.getenv('LANGSMITH_API_KEY', '').strip()
    if enabled and not api_key:
        print('Warning: --langsmith specified but LANGSMITH_API_KEY is not set.')
        enabled = False
    os.environ['LANGSMITH_TRACING'] = 'true' if enabled else 'false'
    os.environ.setdefault('LANGSMITH_PROJECT', 'Scientific-RAG')
    return enabled


def print_answer(result: RagAnswer, streamed: bool) -> None:
    if not streamed:
        print(style('Answer', Ansi.GREEN, Ansi.BOLD))
        print(result.answer)
    print()
    if result.invalid_citations:
        print(style(f'⚠ citations without a matching source: {result.invalid_citations}', Ansi.YELLOW))
    if result.cited:
        print(style('References', Ansi.CYAN, Ansi.BOLD))
        for source in result.cited:
            print(style(f'[{source.n}] ', Ansi.CYAN) + source.citation())
    elif result.sources:
        print(style('No inline citations in the answer. Retrieved:', Ansi.YELLOW))
        for source in result.sources:
            print(style(f'[{source.n}] ', Ansi.DIM) + source.citation())
    print()


def export_answer(result: RagAnswer) -> Path:
    ANSWERS_DIR.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r'[^a-z0-9]+', '-', result.question.lower())[:60].strip('-') or 'answer'
    path = ANSWERS_DIR / f"{datetime.now():%Y%m%d-%H%M%S}_{slug}.md"
    lines = [f'# {result.question}', '', f'*{result.pipeline} · {result.model} · {datetime.now():%Y-%m-%d %H:%M}*', '',
             result.answer, '', '## References', '']
    for source in result.cited or result.sources:
        lines.append(f'[{source.n}] {source.citation()}' + (f'  \n  `{source.pdf_path}`' if source.pdf_path else ''))
    lines += ['', '## Excerpts', '']
    for source in result.cited or result.sources:
        lines += [f'### [{source.n}] {source.citation()}', '', source.text, '']
    path.write_text('\n'.join(lines), encoding='utf-8')
    return path


def parse_filter(args: List[str], retriever: Retriever) -> Optional[Dict[str, Any]]:
    if not args or args == ['clear']:
        return None
    filters: Dict[str, Any] = {}
    for arg in args:
        key, _, value = arg.partition('=')
        if key == 'paper':
            filters['doc_ids'] = retriever.resolve_papers(value)
            if not filters['doc_ids']:
                print(style(f'No paper matches "{value}"', Ansi.YELLOW))
                return None
        elif key in ('year_min', 'year_max'):
            filters[key] = int(value)
        elif key == 'role':
            filters['roles'] = value.split(',')
        elif key == 'type':
            filters['types'] = value.split(',')
    return filters


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Scientific RAG assistant over the paper knowledge base.')
    parser.add_argument('--pipeline', choices=['chain', 'agent'], default='chain')
    parser.add_argument('--backend', choices=sorted(PROVIDERS), default=RAG_LLM_BACKEND)
    parser.add_argument('--model', default=None,
                        help='Catalog alias (flash, flash-lite, pro, nemotron, ...) or provider:model ref. Defaults to MODEL_LLM.')
    parser.add_argument('--list-models', action='store_true', help='Show the recommended models for answers and the agent, then exit.')
    parser.add_argument('--conversation', default=None,
                        help='Continue a saved web-UI conversation (id from the URL #c=<id>); turns are saved to it.')
    parser.add_argument('--collection', default=DEFAULT_COLLECTION)
    parser.add_argument('--summary-collection', default=DEFAULT_SUMMARY_COLLECTION)
    parser.add_argument('--chroma-dir', default=DEFAULT_CHROMA_DIR)
    parser.add_argument('-k', '--top-k', type=int, default=TOP_K)
    parser.add_argument('--paper', action='append', help='Restrict retrieval to a paper (doc_id or title fragment); repeatable.')
    parser.add_argument('--dense-only', action='store_true', help='Disable BM25 (dense retrieval only).')
    parser.add_argument('--query', default=None, help='Answer one question and exit.')
    parser.add_argument('--export', action='store_true', help='With --query: also save the answer to output/answers/.')
    parser.add_argument('--no-context', action='store_true', help='Do not use or store conversation history.')
    parser.add_argument('--clear-history', action='store_true')
    parser.add_argument('--verbose', action='store_true', help='Show agent tool calls.')
    parser.add_argument('--langsmith', action='store_true')
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.list_models:
        print(model_catalog.format_table('answer'))
        print()
        print(model_catalog.format_table('explore'))
        return
    configure_langsmith(args.langsmith)
    retriever = get_retriever(args.collection, args.summary_collection, args.chroma_dir)
    model_name = model_catalog.resolve(args.model, 'explore' if args.pipeline == 'agent' else 'answer') if args.model else MODEL_NAME
    model = build_chat_model(args.backend, model_name, verbose=args.verbose)
    pipeline, k = args.pipeline, args.top_k
    filters: Optional[Dict[str, Any]] = None
    if args.paper:
        filters = {'doc_ids': [d for name in args.paper for d in retriever.resolve_papers(name)]}

    context_manager: Optional[ContextManager] = None
    store: Optional[ConversationStore] = None
    if args.conversation:
        store = ConversationStore(CONVERSATIONS_DIR)
        if not store.exists(args.conversation):
            raise SystemExit(f'No saved conversation {args.conversation!r} (see logs/conversations/index.json).')
    elif not args.no_context:
        CONTEXT_HISTORY_FILE.parent.mkdir(parents=True, exist_ok=True)
        context_manager = ContextManager(max_messages=50, max_context_length=8000, history_file=CONTEXT_HISTORY_FILE)
        if args.clear_history:
            context_manager.clear()
        else:
            context_manager.load()

    def ask(question: str) -> RagAnswer:
        if store:
            history = store.history(args.conversation)
        else:
            history = context_manager.get_messages_for_prompt() if context_manager else []
        streamed = pipeline == 'chain'
        if streamed:
            print(style('Answer', Ansi.GREEN, Ansi.BOLD))
        result = answer_question(
            question, history=history, pipeline=pipeline, retriever=retriever, model=model, backend=args.backend,
            k=k, filters=filters, hybrid=not args.dense_only, verbose=args.verbose,
            on_token=(lambda t: print(t, end='', flush=True)) if streamed else None,
        )
        if streamed:
            print()
        print_answer(result, streamed)
        if store:
            store.append(args.conversation, question, result.answer, [s.to_dict() for s in result.cited])
        elif context_manager:
            context_manager.add_user_query(question)
            context_manager.add_assistant_response(result.answer, sources=[s.to_dict() for s in result.cited])
        return result

    if args.query:
        result = ask(args.query)
        if args.export:
            print(style(f'Saved to {export_answer(result)}', Ansi.GREEN))
        return

    width = 72
    print(style('+' + '-' * (width - 2) + '+', Ansi.CYAN))
    print(style('|' + ' Scientific RAG Assistant '.center(width - 2) + '|', Ansi.CYAN, Ansi.BOLD))
    info = f' {pipeline} | {args.backend}:{model_name} | {args.collection} | k={k}'
    print(style('|' + info[: width - 2].ljust(width - 2) + '|', Ansi.CYAN))
    print(style('+' + '-' * (width - 2) + '+', Ansi.CYAN))
    print(style("Ask a question, or /help for commands.\n", Ansi.DIM))

    last: Optional[RagAnswer] = None
    while True:
        try:
            line = input(style('Question > ', Ansi.CYAN, Ansi.BOLD)).strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        if not line.startswith('/'):
            try:
                last = ask(line)
            except Exception as exc:  # keep the session alive on API errors
                print(style(f'\nError: {exc}\n', Ansi.YELLOW))
            continue
        command, *rest = line.split()
        command = command.lower()
        if command in ('/exit', '/quit'):
            break
        elif command == '/help':
            print(HELP)
        elif command == '/papers':
            for paper in retriever.list_papers():
                kinds = ', '.join(paper.get('summary_kinds', []))
                print(f"  {paper['doc_id']:<45} {paper.get('year') or '    '}  {str(paper['title'])[:70]}"
                      + style(f'  [{kinds}]' if kinds else '', Ansi.DIM))
        elif command == '/find' and rest:
            for hit in retriever.search_papers(' '.join(rest)):
                print(f"  {hit.doc_id:<40} {hit.year or '    '}  {hit.title[:60]}")
                print(style(f'      {hit.gist[:160]}', Ansi.DIM))
        elif command == '/summary' and rest:
            kind = rest[1] if len(rest) > 1 else None
            summary = retriever.get_summary(rest[0], kind)
            if not summary:
                print(style('No stored summary for that paper.', Ansi.YELLOW))
            else:
                print(style(f"{summary['title']} ({summary.get('year') or 'n.d.'}) — {summary['kind']} "
                            f"[available: {', '.join(summary['available_kinds'])}]", Ansi.BOLD))
                print(style('(AI-generated summary for browsing; answers use the full article text)', Ansi.DIM))
                print(summary['text'])
        elif command == '/inventory' and rest and rest[0] in FACETS:
            rows = get_inventory().entries(rest[0], query=' '.join(rest[1:]))
            coverage = get_inventory().coverage()
            print(style(f"{len(rows)} {rest[0]} from {coverage['extracted']}/{coverage['total']} papers", Ansi.BOLD))
            for entry in rows:
                mark = '' if entry['verified'] else style('  (unverified)', Ansi.DIM)
                print(f"  {entry['name']:<45} {entry['count']:>3} paper(s){mark}")
                print(style('      ' + ', '.join(sorted({p['doc_id'] for p in entry['papers']}))[:200], Ansi.DIM))
        elif command == '/sources':
            for source in (last.sources if last else []):
                print(style(f'\n[{source.n}] {source.citation()}', Ansi.CYAN, Ansi.BOLD))
                print(source.text)
        elif command == '/filter':
            filters = parse_filter(rest, retriever)
            print(style(f'filters: {filters}', Ansi.DIM))
        elif command == '/k' and rest and rest[0].isdigit():
            k = int(rest[0])
        elif command == '/pipeline' and rest and rest[0] in ('chain', 'agent'):
            pipeline = rest[0]
        elif command == '/export':
            print(style(f'Saved to {export_answer(last)}', Ansi.GREEN) if last else 'Nothing to export yet.')
        elif command == '/clear':
            if context_manager:
                context_manager.clear()
            print(style('History cleared.', Ansi.DIM))
        else:
            print(HELP)


if __name__ == '__main__':
    main()

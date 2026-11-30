"""Corpus inventory: every item of the profile's categories (KB_PROFILE; the
default agent-security profile has benchmarks, attacks, defenses, metrics,
baselines) across all papers,
aggregated from ``processed/facets.json`` (see facets.py).

Unlike retrieval, the inventory is exhaustive: "list all benchmarks" is
answered from the complete table, with each paper's verbatim evidence.

Grouping (no LLM), in order:

1. names are folded to a key: case, spaces, hyphens, generic suffixes
   ("AgentDojo benchmark"), a parenthetical acronym and, for multi-word
   names, a final plural are ignored, so "Llama Guard" = "LlamaGuard" and
   "Direct Prompt Injections (DPI)" = "Direct Prompt Injection (DPI)";
   names sharing an acronym are one entry; static/json/facet_aliases.json
   merges anything else by hand;
2. versions join their family when the family itself is an entry
   ("LlamaGuard3", "Llama-Guard-3-8B" -> "LlamaGuard", shown as aliases);
3. the profile's exclusions drop known misfits (and evaluated LLMs from the
   baselines); ``_category`` in the alias file moves a name to a category;
4. an item belongs to ONE of the profile's "kind" categories (e.g.
   benchmarks, attacks, defenses, metrics): the one most papers extracted
   it as; the others are kept in ``also_listed_as``. Categories that are a
   role (e.g. baselines) keep their items;
5. per paper: all roles (strongest first; ``role`` is the strongest) and a
   check level: ``name_in_quote`` (quote found in the paper and it names the
   item), ``quote`` (quote found), ``scan`` (a passing mention found by the
   name scan), ``none`` (quote not found).
"""

from __future__ import annotations

import csv
import io
import json
import re
import threading
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .facets import FACET_LABELS, FACETS, OUTPUT_DIR, PROFILE, document_paths, facets_path, normalize

ALIASES_FILE = Path(__file__).resolve().parents[1] / 'static' / 'json' / 'facet_aliases.json'

# Generic trailing words dropped when grouping names ("AgentDojo benchmark" =
# "AgentDojo"); only at the end, so "attack success rate" keeps its "attack".
_SUFFIX = re.compile(r'\s+(benchmark|dataset|suite|attack|defen[cs]e|method|framework|metric|technique|score)s?$')
_ACRONYM = re.compile(r'^(.*\S)\s*\(([^()]{2,15})\)$')  # "attack success rate (ASR)"
# Trailing version / size / variant tokens ("3", "8b", "v2", "instruct").
_VERSION = re.compile(r'(\d+(\.\d+)*[a-z]?|\d+(\.\d+)?[bmk]|v\d+(\.\d+)*|instruct|chat|base|it|turbo|mini|nano)')
# Evaluated LLMs, kept out of facets with exclude_model_names (baselines).
MODEL_NAME = re.compile(
    r'^(gpt|chatgpt|claude|llama|qwen|mistral|mixtral|ministral|gemma|gemini|phi|deepseek|vicuna|falcon|o\d|grok|'
    r'command|yi|internlm|glm|chatglm|baichuan|olmo|nemotron|granite|kimi)'
    r'([\s\-_.:]*(\d+(\.\d+)*[a-z]?|\d+(\.\d+)?[bmk]|v\d+(\.\d+)*|instruct|chat|turbo|mini|nano|pro|flash|lite|sonnet|'
    r'opus|haiku|base|it|hf|preview|latest|r1|large|small|medium|bf16|fp16|int8|awq|gguf|\d{4}))*$', re.I)
CHECK_RANK = {'name_in_quote': 3, 'quote': 2, 'scan': 1, 'none': 0}


def _load_aliases() -> Dict[str, Any]:
    """{facet: {variant (casefolded): canonical display name}}; "*" applies to
    all facets; ``_category``: {name (casefolded): facet} moves a name."""
    try:
        raw = json.loads(ALIASES_FILE.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {}
    aliases: Dict[str, Any] = {facet: {k.casefold(): v for k, v in mapping.items()} for facet, mapping in raw.items()
                               if isinstance(mapping, dict) and not facet.startswith('_')}
    aliases['_category'] = {k.casefold(): v for k, v in (raw.get('_category') or {}).items()}
    return aliases


def canonical(name: str) -> str:
    """Readable grouping form: casefolded, acronym in parentheses removed,
    generic suffixes dropped, punctuation and version separators folded."""
    text = name.casefold().strip()
    match = _ACRONYM.match(text)
    if match:
        text = match.group(1)
    text = re.sub(r'(?<=\d)[._](?=\d)', '.', text)
    text = ' '.join(re.sub(r'[^\w.]+', ' ', text).split())
    text = re.sub(r'^the\s+', '', text)
    while _SUFFIX.search(text):
        text = _SUFFIX.sub('', text)
    return text or name.casefold().strip()


def group_key(name: str) -> str:
    """The grouping key: ``canonical`` without spaces, and without a final
    plural for multi-word names ("prompt injections" = "prompt injection")."""
    words = canonical(name).split()
    if len(words) > 1 and len(words[-1]) > 4 and words[-1].endswith('s') and not words[-1].endswith(('ss', 'us', 'is')):
        words[-1] = words[-1][:-1]
    return ''.join(words).replace('_', '')


def family_key(name: str) -> str:
    """``group_key`` without a trailing version / size ("Llama-Guard-3-8B" -> "llamaguard")."""
    words = canonical(name).replace('/', ' ').split()
    while len(words) > 1 and _VERSION.fullmatch(words[-1]):
        words.pop()
    key = ''.join(words).replace('_', '')
    return re.sub(r'(?<=[a-z]{4})\d+(\.\d+)*$', '', key) or key


def is_model_name(name: str) -> bool:
    return bool(MODEL_NAME.match(name.strip()))


def _names_in(evidence: str, names: List[str]) -> bool:
    text = normalize(evidence)
    compact = text.replace(' ', '')
    for name in names:
        needle = normalize(name)
        if needle and (needle in text or needle.replace(' ', '') in compact):
            return True
    return False


def _check(item: dict, names: List[str]) -> str:
    if item.get('source') == 'scan':
        return 'scan'
    if not item.get('verified'):
        return 'none'
    return 'name_in_quote' if _names_in(item.get('evidence', ''), names) else 'quote'


def _role_order(facet: str) -> List[str]:
    return list(PROFILE.roles.get(facet, ())) + ['mentioned']


def _merge_papers(papers: List[dict], facet: str) -> List[dict]:
    """One row per paper: a paper naming the same entity twice (e.g. "ASR"
    and "attack success rate") keeps its best evidence and all its roles."""
    order = _role_order(facet)
    rank = {role: i for i, role in enumerate(order)}
    merged: Dict[str, dict] = {}
    for paper in sorted(papers, key=lambda p: -CHECK_RANK[p['check']]):
        kept = merged.setdefault(paper['doc_id'], {**paper, 'roles': []})
        if paper['role'] and paper['role'] not in kept['roles']:
            kept['roles'].append(paper['role'])
    for paper in merged.values():
        paper['roles'].sort(key=lambda role: rank.get(role, len(order)))
        paper['role'] = paper['roles'][0] if paper['roles'] else ''
    return sorted(merged.values(), key=lambda p: (-CHECK_RANK[p['check']], str(p['title']).lower()))


class Inventory:
    """Aggregated facets, rebuilt when any facets.json (or the alias file) changes."""

    def __init__(self, output_dir: Path = OUTPUT_DIR, check_interval: float = 2.0):
        self.output_dir = output_dir
        # Files are checked for changes at most this often (one request reads
        # entries, counts and coverage; a large library has thousands of files).
        self.check_interval = check_interval
        self._checked_at = float('-inf')
        self._lock = threading.Lock()
        self._signature: Optional[tuple] = None
        self._entries: Dict[str, List[dict]] = {}
        self._coverage: Dict[str, Any] = {}

    def _current_signature(self, documents: List[Path]) -> tuple:
        stamps = []
        for document in documents:
            path = facets_path(document)
            stamps.append((str(path), path.stat().st_mtime_ns if path.exists() else 0))
        alias_stamp = ALIASES_FILE.stat().st_mtime_ns if ALIASES_FILE.exists() else 0
        return tuple(stamps) + (alias_stamp,)

    def _refresh(self) -> None:
        now = time.monotonic()
        if now - self._checked_at < self.check_interval:
            return
        self._checked_at = now
        documents = document_paths(self.output_dir)
        signature = self._current_signature(documents)
        if signature == self._signature:
            return
        records, missing = [], []
        for document in documents:
            try:
                records.append(json.loads(facets_path(document).read_text(encoding='utf-8')))
            except (OSError, ValueError):
                missing.append(document.parent.parent.name)
        self._entries, excluded = aggregate(records, _load_aliases())
        self._coverage = {'extracted': len(records), 'total': len(documents), 'missing': sorted(missing),
                          'excluded': excluded, 'profile': PROFILE.name}
        self._signature = signature

    def entries(self, facet: str, query: str = '', doc_ids: Optional[List[str]] = None,
                verified_only: bool = False) -> List[dict]:
        if facet not in FACETS:
            raise ValueError(f'Unknown facet {facet!r}; expected one of {FACETS}')
        with self._lock:
            self._refresh()
            rows = self._entries.get(facet, [])
        needle = query.casefold().strip()
        result = []
        for entry in rows:
            papers = entry['papers']
            if doc_ids:
                papers = [p for p in papers if p['doc_id'] in doc_ids]
            if verified_only:
                papers = [p for p in papers if p['verified']]
            if not papers:
                continue
            if needle and needle not in ' '.join([entry['name'], *entry['aliases'],
                                                   *(p['title'] for p in papers)]).casefold():
                continue
            result.append({**entry, 'papers': papers, 'count': len({p['doc_id'] for p in papers})})
        if doc_ids or verified_only:  # counts changed: keep "most papers first"
            result.sort(key=lambda e: (-e['count'], e['name'].lower()))
        return result

    def coverage(self) -> Dict[str, Any]:
        with self._lock:
            self._refresh()
            return dict(self._coverage)

    def counts(self) -> Dict[str, int]:
        with self._lock:
            self._refresh()
            return {facet: len(rows) for facet, rows in self._entries.items()}


def aggregate(records: List[dict], aliases: Dict[str, Any]) -> Tuple[Dict[str, List[dict]], Dict[str, int]]:
    """facets.json records -> ({facet: entries}, {facet: excluded items})."""
    kinds = [f.id for f in PROFILE.facets if f.kind]
    moves: Dict[str, str] = {k: v for k, v in (aliases.get('_category') or {}).items() if v in FACETS}
    excluded: Dict[str, int] = defaultdict(int)

    # (facet, display, record, item, is_mention) for every item kept.
    items: List[Tuple[str, str, dict, dict, bool]] = []
    names_by_facet = {facet: {**aliases.get('*', {}), **aliases.get(facet, {})} for facet in FACETS}
    for record in records:
        for facet in FACETS:
            sources = [(i, False) for i in (record.get('facets') or {}).get(facet, [])] + \
                      [(i, True) for i in (record.get('mentions') or {}).get(facet, [])]
            for item, mention in sources:
                display = names_by_facet[facet].get(item['name'].casefold(), item['name'])
                target = moves.get(display.casefold()) or moves.get(item['name'].casefold()) or facet
                target_def = PROFILE.facet(target)
                if target_def.excludes(display) or (target_def.exclude_model_names and is_model_name(display)):
                    excluded[target] += 1
                    continue
                items.append((target, display, record, item, mention))

    # 1. Keys per facet (acronym links included).
    groups: Dict[str, Dict[str, dict]] = {facet: {} for facet in FACETS}
    for facet in FACETS:
        facet_items = [x for x in items if x[0] == facet]
        by_acronym: Dict[str, str] = {}
        for _, display, _, _, _ in facet_items:
            match = _ACRONYM.match(display.strip())
            if match and sum(c.isupper() for c in match.group(2)) >= 2:
                by_acronym.setdefault(group_key(match.group(2)), group_key(display))
        for _, display, record, item, mention in facet_items:
            match = _ACRONYM.match(display.strip())
            key = group_key(display)
            if match and sum(c.isupper() for c in match.group(2)) >= 2:
                key = by_acronym.get(group_key(match.group(2)), key)
            key = by_acronym.get(key, key)  # a bare acronym joins its long form
            entry = groups[facet].setdefault(key, {'key': key, 'facet': facet, 'names': defaultdict(int),
                                                   'papers': [], 'votes': 0})
            entry['names'][display] += 1
            entry['votes'] += 0 if mention else 1
            names = [display, item['name']] + ([match.group(1), match.group(2)] if match else [])
            check = _check(item, names)
            entry['papers'].append({
                'doc_id': record['doc_id'], 'title': record.get('title') or record['doc_id'],
                'year': record.get('year'), 'name': item['name'], 'role': item.get('role', ''),
                'evidence': item.get('evidence', ''), 'section': item.get('section', ''),
                'check': check, 'verified': check != 'none',
            })

    # 2. Versions join their family when the family is an entry of its own.
    for facet in FACETS:
        by_key = groups[facet]
        for key in list(by_key):
            entry = by_key.get(key)
            if entry is None:
                continue
            family = min((family_key(n) for n in entry['names']), key=len)
            if family != key and family in by_key:
                _absorb(by_key[family], by_key.pop(key))

    # 3. One kind category per item: where most papers extracted it.
    homes: Dict[str, List[str]] = defaultdict(list)
    for facet in kinds:
        for key in groups[facet]:
            homes[key].append(facet)
    for key, facets in homes.items():
        if len(facets) < 2:
            continue
        winner = max(facets, key=lambda f: (groups[f][key]['votes'], len(groups[f][key]['papers']),
                                            -kinds.index(f)))
        home = groups[winner][key]
        for facet in facets:
            if facet != winner:
                _absorb(home, groups[facet].pop(key))
                home.setdefault('also_listed_as', set()).add(facet)

    entries: Dict[str, List[dict]] = {}
    for facet, by_key in groups.items():
        rows = []
        for entry in by_key.values():
            # Most frequent spelling wins; on ties prefer one with its acronym
            # ("Attack Success Rate (ASR)"), then the shortest ("AgentDojo").
            entry['name'] = max(entry['names'].items(),
                                key=lambda kv: (kv[1], bool(_ACRONYM.match(kv[0])), -len(kv[0])))[0]
            entry['papers'] = _merge_papers(entry['papers'], facet)
            entry['count'] = len({p['doc_id'] for p in entry['papers']})
            entry['verified'] = any(p['verified'] for p in entry['papers'])
            entry['aliases'] = sorted(n for n in entry.pop('names') if n != entry['name'])
            entry['also_listed_as'] = sorted(entry.get('also_listed_as') or [])
            entry.pop('votes', None)
            rows.append(entry)
        rows.sort(key=lambda e: (-e['count'], e['name'].lower()))
        entries[facet] = rows
    return entries, dict(excluded)


def _absorb(into: dict, other: dict) -> None:
    for name, count in other['names'].items():
        into['names'][name] += count
    into['papers'] += other['papers']
    into['votes'] += other['votes']
    if other.get('also_listed_as'):
        into.setdefault('also_listed_as', set()).update(other['also_listed_as'])


def suggest_aliases(store: 'Inventory', threshold: float = 0.88) -> List[Dict[str, Any]]:
    """Entries of one category that look like the same thing (similar keys, or
    one is the other's initials, e.g. "ASR" / "Attack Success Rate"); the
    one in fewer papers is suggested as an alias of the other. For review:
    nothing is applied."""
    from difflib import SequenceMatcher

    suggestions = []
    for facet in FACETS:
        rows = store.entries(facet)
        keys = [(group_key(e['name']), e) for e in rows]
        for i, (key_a, a) in enumerate(keys):
            initials_a = ''.join(w[0] for w in canonical(a['name']).split() if w)
            for key_b, b in keys[i + 1:]:
                initials_b = ''.join(w[0] for w in canonical(b['name']).split() if w)
                similar = min(len(key_a), len(key_b)) >= 4 and SequenceMatcher(None, key_a, key_b).ratio() >= threshold
                acronym = (len(key_b) >= 2 and key_b == initials_a and len(initials_a) >= 2) or \
                          (len(key_a) >= 2 and key_a == initials_b and len(initials_b) >= 2)
                # Different numbers are different versions (AIME 2024 / 2025), not typos.
                if (similar or acronym) and re.findall(r'\d+', key_a) == re.findall(r'\d+', key_b):
                    keep, merge = (a, b) if (a['count'], -len(a['name'])) >= (b['count'], -len(b['name'])) else (b, a)
                    suggestions.append({'facet': facet, 'merge': merge['name'], 'into': keep['name'],
                                        'why': 'initials' if acronym else 'similar spelling',
                                        'papers': [merge['count'], keep['count']]})
    return suggestions


_INVENTORY: Optional[Inventory] = None


def get_inventory() -> Inventory:
    global _INVENTORY
    if _INVENTORY is None:
        _INVENTORY = Inventory()
    return _INVENTORY


# ----------------------------------------------------------------------
# Question routing
# ----------------------------------------------------------------------

# Cues that the user wants the complete list, not an answer about one paper.
_STRONG_ENUMERATE = re.compile(
    r'\b(all|every|list|enumerate|overview|inventory|catalog(?:ue)?|how many|available|existing|'
    r'across|in (?:the|my|our) (?:corpus|library|literature|papers|bibliography))\b', re.I)
_WEAK_ENUMERATE = re.compile(r'\b(which|what)\b', re.I)
# Questions about the papers of the corpus as a whole: "which of the articles
# present a new benchmark?", "papers that propose a defense".
_CORPUS_QUESTION = re.compile(
    r'\b(?:which|what)\s+(?:of\s+(?:the|my|our)\s+)?(?:papers?|articles?|works?|studies|publications?)\b'
    r'|\b(?:papers?|articles?|works?|studies|publications?)\s+(?:that|which|where|introducing|proposing|presenting'
    r'|releasing|using|evaluating)\b', re.I)
# The words that name each category in a question (from the profile).
_FACET_WORDS = {f.id: f.question_words for f in PROFILE.facets if f.question_words}


def detect(question: str, scoped: bool = False) -> Optional[str]:
    """The facet an enumeration question asks for, or None.

    A facet word plus a "complete list" cue routes to the inventory ("list all
    benchmarks", "which datasets are available?"). A bare "which/what" only
    counts when the question is scoped to papers ("what benchmarks does it
    use?" with a paper selected); otherwise "what benchmarks does CaMeL use?"
    stays with normal retrieval, which reads that paper's text."""
    text = question.strip()
    corpus_wide = _STRONG_ENUMERATE.search(text) or _CORPUS_QUESTION.search(text)
    if not (corpus_wide or (scoped and _WEAK_ENUMERATE.search(text))):
        return None
    found = [(m.start(), facet) for facet, words in _FACET_WORDS.items()
             for m in [re.search(rf'\b({words})\b', text, re.I)] if m]
    return min(found)[1] if found else None


_INTRODUCES = re.compile(r'\b(new|novel|introduc\w*|propos\w*|present\w*|releas\w*|creat\w*|contribut\w*)\b', re.I)
_EVALUATES = re.compile(r'\b(evaluat\w*|tested|test(?:s|ing)?\s+on|experiments?\s+(?:on|with)|uses?|used|using|runs?\s+on)\b', re.I)
_INTRO_ROLES: Dict[str, str] = dict((PROFILE.role_questions or {}).get('introduces') or {})
_EVAL_ROLES: Dict[str, str] = dict((PROFILE.role_questions or {}).get('evaluates') or {})


def _role_matches() -> Dict[str, set]:
    """Which stored roles answer a role question: a paper that introduces a
    benchmark (or trains on it) also evaluates on it."""
    matches: Dict[str, set] = {}
    for facet in FACETS:
        intro, evaluated = _INTRO_ROLES.get(facet), _EVAL_ROLES.get(facet)
        if intro:
            matches.setdefault(intro, set()).add(intro)
        if evaluated:
            extra = {intro} if intro else set()
            if 'training' in PROFILE.roles.get(facet, ()):
                extra.add('training')
            matches.setdefault(evaluated, set()).update({evaluated, *extra})
    return matches


ROLE_MATCHES = _role_matches()


def detect_role(question: str, facet: str) -> Optional[str]:
    """The role a question asks about: "papers that present a NEW benchmark"
    -> introduced; "defenses that are evaluated" -> evaluated; else None."""
    if _INTRODUCES.search(question) and facet in _INTRO_ROLES:
        return _INTRO_ROLES[facet]
    if _EVALUATES.search(question) and facet in _EVAL_ROLES:
        return _EVAL_ROLES[facet]
    return None


def has_role(paper: dict, role: str) -> bool:
    roles = paper.get('roles') or str(paper.get('role', '')).split(', ')
    return bool(set(roles) & ROLE_MATCHES.get(role, {role}))


def is_enumeration(question: str) -> bool:
    """A "complete list" cue without a facet (e.g. "list all papers on memory")."""
    return bool(_STRONG_ENUMERATE.search(question))


# ----------------------------------------------------------------------
# Export
# ----------------------------------------------------------------------


def to_csv(rows: List[dict]) -> str:
    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow(['facet', 'name', 'aliases', 'also_listed_as', 'papers', 'doc_id', 'paper_title', 'year',
                     'role', 'roles', 'section', 'check', 'evidence'])
    for entry in rows:
        for paper in entry['papers']:
            writer.writerow([entry['facet'], entry['name'], '; '.join(entry['aliases']),
                             '; '.join(entry.get('also_listed_as') or []), entry['count'],
                             paper['doc_id'], paper['title'], paper.get('year') or '', paper['role'],
                             '; '.join(paper.get('roles') or [paper['role']]), paper['section'],
                             paper.get('check', 'quote' if paper['verified'] else 'none'), paper['evidence']])
    return out.getvalue()


def to_markdown(facet: str, rows: List[dict], coverage: Dict[str, Any]) -> str:
    def cell(value: Any) -> str:
        return str(value or '').replace('|', '\\|').replace('\n', ' ')

    lines = [f'# {FACET_LABELS[facet]}', '',
             f"{len(rows)} entries from {coverage.get('extracted', 0)}/{coverage.get('total', 0)} papers.", '',
             '| Name | Papers | Used in |', '|---|---|---|']
    for entry in rows:
        papers = '; '.join(f"{cell(p['title'])} ({p.get('year') or 'n.d.'}, {'/'.join(p.get('roles') or [p['role']])}"
                           f"{'' if p['verified'] else ', unverified'})" for p in entry['papers'])
        name = cell(entry['name']) + (f" ({cell(', '.join(entry['aliases']))})" if entry['aliases'] else '')
        lines.append(f"| {name} | {entry['count']} | {papers} |")
    return '\n'.join(lines) + '\n'

"""Quality of the corpus inventory (no LLM): spot checks and indicators.

    uv run python -m scripts.eval_inventory              # report
    uv run python -m scripts.eval_inventory --json

Spot checks come from tests/inventory_eval.json (known facts, known
misplacements, spellings that must be one entry, names that must be in one
category). Indicators are computed on the whole inventory, independently of
how it groups names:

- near duplicates: entries in the same facet whose names are equal once case,
  spaces, hyphens and a trailing version / size are ignored;
- cross-category: names found in more than one of the profile's "kind"
  facets (agent-security: benchmarks, attacks, defenses, metrics);
- model names in the facets whose profile excludes them
  (``exclude_model_names``, e.g. baselines: evaluated LLMs are not baselines);
- singletons and the share of evidence that names the item.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

from kb.profiles import active_profile

from .inventory import Inventory, get_inventory

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SPOTS = ROOT / 'tests' / 'inventory_eval.json'
KIND_FACETS = active_profile().kind_ids
# Facets where model names do not belong (the profile's exclude_model_names).
MODEL_FREE_FACETS = tuple(f.id for f in active_profile().facets if f.exclude_model_names)
_VERSION = re.compile(r'(\d+(\.\d+)*[a-z]?|\d+[bm]|v\d+(\.\d+)*|instruct|chat|base|it)$')
MODEL_NAME = re.compile(
    r'^(gpt|chatgpt|claude|llama|qwen|mistral|mixtral|ministral|gemma|gemini|phi|deepseek|vicuna|falcon|o\d|grok|'
    r'command|yi|internlm|glm|chatglm|baichuan|olmo|nemotron|granite|kimi)'
    r'([\s\-_.:]*(\d+(\.\d+)*[a-z]?|\d+(\.\d+)?[bmk]|v\d+(\.\d+)*|instruct|chat|turbo|mini|nano|pro|flash|lite|sonnet|'
    r'opus|haiku|base|it|hf|preview|latest|r1|large|small|medium|bf16|fp16|int8|awq|gguf|\d{4}))*$', re.I)


def loose_key(name: str) -> str:
    """Case, spaces, hyphens and a trailing version/size ignored ("Llama-Guard-3-8B" -> "llamaguard")."""
    text = re.sub(r'\s*\([^()]*\)\s*$', '', name.casefold())
    tokens = re.findall(r'[a-z0-9.]+', text)
    while len(tokens) > 1 and _VERSION.fullmatch(tokens[-1]):
        tokens.pop()
    compact = ''.join(tokens)
    return re.sub(r'(?<=[a-z]{4})\d+$', '', compact) or compact


def _names(entry: dict) -> List[str]:
    return [entry['name'], *entry.get('aliases', [])]


def _find(rows: List[dict], name: str) -> List[dict]:
    wanted = name.casefold()
    return [e for e in rows if any(n.casefold() == wanted for n in _names(e))]


def indicators(store: Inventory) -> Dict[str, Any]:
    facets = list(store.counts())
    per_facet, near_duplicates, examples = {}, 0, []
    where: Dict[str, set] = defaultdict(set)
    for facet in facets:
        rows = store.entries(facet)
        groups: Dict[str, List[str]] = defaultdict(list)
        for entry in rows:
            groups[loose_key(entry['name'])].append(entry['name'])
            if facet in KIND_FACETS:
                where[loose_key(entry['name'])].add(facet)
        dups = {k: v for k, v in groups.items() if len(v) > 1}
        near_duplicates += sum(len(v) - 1 for v in dups.values())
        examples += [f'{facet}: {" | ".join(v)}' for v in list(dups.values())[:3]]
        papers = [p for e in rows for p in e['papers']]
        per_facet[facet] = {
            'entries': len(rows), 'singletons': sum(e['count'] == 1 for e in rows),
            'name_in_evidence': round(sum(p.get('check') == 'name_in_quote' or
                                          (bool(p['evidence']) and any(n.casefold() in p['evidence'].casefold() for n in [p['name']]))
                                          for p in papers) / max(1, len(papers)), 3),
        }
    cross = sorted(k for k, v in where.items() if len(v) > 1)
    models = sorted({e['name'] for facet in MODEL_FREE_FACETS if facet in facets
                     for e in store.entries(facet) if MODEL_NAME.match(e['name'].strip())})
    return {'facets': per_facet, 'near_duplicates': near_duplicates, 'near_duplicate_examples': examples[:10],
            'cross_category': len(cross), 'cross_category_examples': cross[:10],
            'model_names_in_baselines': len(models), 'model_name_examples': models[:10]}


def spot_checks(store: Inventory, spots: Dict[str, Any]) -> Dict[str, Any]:
    results: Dict[str, List[Dict[str, Any]]] = {'must_include': [], 'must_exclude': [], 'same_entry': [],
                                                'single_category': []}
    for facet, name, doc_id, role in spots.get('must_include', []):
        entries = _find(store.entries(facet), name)
        paper = next((p for e in entries for p in e['papers'] if p['doc_id'] == doc_id), None)
        roles = set((paper or {}).get('roles') or str((paper or {}).get('role', '')).split(', '))
        ok = paper is not None and role in roles
        results['must_include'].append({'check': f'{facet}: {name} / {doc_id} ({role})', 'ok': ok,
                                        'got': sorted(roles) if paper else 'missing'})
    for facet, name in spots.get('must_exclude', []):
        found = _find(store.entries(facet), name) if facet in store.counts() else []
        results['must_exclude'].append({'check': f'{facet}: {name}', 'ok': not found})
    for facet, names in spots.get('same_entry', []):
        rows = store.entries(facet)
        entries = {e['name'] for n in names for e in _find(rows, n)}
        present = [n for n in names if _find(rows, n)]
        results['same_entry'].append({'check': f'{facet}: {" = ".join(names)}', 'ok': len(entries) <= 1,
                                      'entries': sorted(entries), 'present': len(present)})
    for name in spots.get('single_category', []):
        facets = [f for f in KIND_FACETS if f in store.counts() and _find(store.entries(f), name)]
        results['single_category'].append({'check': name, 'ok': len(facets) == 1, 'facets': facets})
    score = {k: f"{sum(r['ok'] for r in v)}/{len(v)}" for k, v in results.items()}
    return {'score': score, 'results': results}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--spots', default=str(DEFAULT_SPOTS))
    parser.add_argument('--json', action='store_true')
    args = parser.parse_args()
    store = get_inventory()
    spots = json.loads(Path(args.spots).read_text('utf-8')) if Path(args.spots).is_file() else {}
    if not spots:
        print(f'No spot checks ({args.spots} not found: start from tests/inventory_eval.example.json). '
              'Showing the indicators only.')
    report = {'indicators': indicators(store), **spot_checks(store, spots)}
    if args.json:
        print(json.dumps(report, indent=1, ensure_ascii=False))
        return
    ind = report['indicators']
    for facet, stats in ind['facets'].items():
        print(f"{facet:<11} {stats['entries']:>4} entries, {stats['singletons']:>4} in one paper, "
              f"name in evidence {stats['name_in_evidence']:.0%}")
    print(f"near duplicates {ind['near_duplicates']}   cross-category {ind['cross_category']}   "
          f"model names in {'/'.join(MODEL_FREE_FACETS) or 'model-free facets'} {ind['model_names_in_baselines']}")
    for example in ind['near_duplicate_examples'][:5]:
        print(f'  e.g. {example}')
    print('spot checks:', ', '.join(f'{k} {v}' for k, v in report['score'].items()))
    for kind, rows in report['results'].items():
        for row in rows:
            if not row['ok']:
                print(f"  FAIL {kind:<15} {row['check']}  {({k: v for k, v in row.items() if k not in ('check', 'ok')})}")


if __name__ == '__main__':
    main()

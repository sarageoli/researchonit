"""Paper-level retrieval quality: hit@k and MRR on tests/retrieval_eval.json.

    uv run python -m scripts.eval_retrieval
    uv run python -m scripts.eval_retrieval --config scientific_chunks_v2:dense

Each collection must be queried with the embedding model it was built with
(see EMBED_PROVIDER); the legacy bge-m3 collection needs EMBED_PROVIDER=ollama.

A question counts as a hit@k when an excerpt of the expected paper is among
the first k results. The per-paper cap is disabled so configurations are
compared on raw ranking.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from .retrieval import Retriever

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIGS = ['scientific_chunks_v2:dense', 'scientific_chunks_v2:hybrid']


def evaluate(retriever: Retriever, questions: list[dict], hybrid: bool, k: int, sparse_only: bool = False) -> dict:
    hits = {1: 0, 3: 0, 5: 0, k: 0}
    reciprocal = 0.0
    misses = []
    started = time.monotonic()
    for item in questions:
        if sparse_only:  # keyword ranking alone (raw, unmerged)
            results = retriever._sparse(item['q'], k, None)
        else:
            results = retriever.search(item['q'], k=k, hybrid=hybrid, per_paper=k)
        ranks = [i for i, s in enumerate(results, start=1) if s.doc_id == item['doc_id']]
        rank = ranks[0] if ranks else None
        for cutoff in hits:
            hits[cutoff] += bool(rank and rank <= cutoff)
        reciprocal += 1.0 / rank if rank else 0.0
        if not rank or rank > 5:
            misses.append((item['doc_id'], rank, [s.doc_id for s in results[:3]]))
    n = len(questions)
    return {
        **{f'hit@{c}': round(v / n, 3) for c, v in sorted(hits.items())},
        'mrr': round(reciprocal / n, 3),
        'avg_latency_s': round((time.monotonic() - started) / n, 2),
        'misses': misses,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--questions', default=str(ROOT / 'tests' / 'retrieval_eval.json'))
    parser.add_argument('--config', action='append', help='collection:dense|sparse|hybrid (repeatable)')
    parser.add_argument('-k', type=int, default=10)
    parser.add_argument('--show-misses', action='store_true')
    args = parser.parse_args()

    if not Path(args.questions).is_file():
        raise SystemExit(f'{args.questions} not found: copy tests/retrieval_eval.example.json there and write '
                         'questions about your own papers ({"q": ..., "doc_id": ...}).')
    questions = json.loads(Path(args.questions).read_text(encoding='utf-8'))
    print(f'{len(questions)} questions')
    for config in args.config or DEFAULT_CONFIGS:
        collection, _, mode = config.partition(':')
        try:
            report = evaluate(Retriever(collection=collection), questions, hybrid=(mode == 'hybrid'), k=args.k,
                              sparse_only=(mode == 'sparse'))
        except ValueError as exc:  # e.g. collection built with another embedding model
            print(f'{config:<36} skipped: {exc}')
            continue
        misses = report.pop('misses')
        print(f'{config:<36} ' + '  '.join(f'{key}={value}' for key, value in report.items()))
        if args.show_misses:
            for miss in misses:
                print(f'    miss: {miss}')


if __name__ == '__main__':
    main()

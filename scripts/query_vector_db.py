"""Inspect retrieval results without an LLM.

    uv run scripts/query_vector_db.py "memory poisoning defenses" -k 8
    uv run scripts/query_vector_db.py "LoCoMo results" --paper A-mem
    uv run scripts/query_vector_db.py "guardrails" --papers      # rank papers instead of excerpts
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.retrieval import get_retriever  # noqa: E402
from scripts.vectorstore import DEFAULT_CHROMA_DIR, DEFAULT_COLLECTION, DEFAULT_SUMMARY_COLLECTION  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description='Query the knowledge base (hybrid dense + BM25).')
    parser.add_argument('query')
    parser.add_argument('-k', '--top-k', type=int, default=8)
    parser.add_argument('--collection', default=DEFAULT_COLLECTION)
    parser.add_argument('--summary-collection', default=DEFAULT_SUMMARY_COLLECTION)
    parser.add_argument('--chroma-dir', default=DEFAULT_CHROMA_DIR)
    parser.add_argument('--paper', action='append', help='Restrict to a paper (doc_id or title fragment).')
    parser.add_argument('--dense-only', action='store_true')
    parser.add_argument('--per-paper', type=int, default=3)
    parser.add_argument('--papers', action='store_true', help='Rank papers instead of excerpts.')
    parser.add_argument('--full', action='store_true', help='Print full excerpt text.')
    args = parser.parse_args()

    retriever = get_retriever(args.collection, args.summary_collection, args.chroma_dir)
    if args.papers:
        for hit in retriever.search_papers(args.query, k=args.top_k):
            print(f'{hit.score:.4f}  {hit.doc_id:<40} {hit.year or "    "}  {hit.title}')
            print(f'        {hit.gist[:200]}')
        return

    filters = None
    if args.paper:
        filters = {'doc_ids': [d for name in args.paper for d in retriever.resolve_papers(name)]}
    for source in retriever.search(args.query, k=args.top_k, filters=filters, hybrid=not args.dense_only,
                                   per_paper=args.per_paper):
        print('=' * 80)
        print(f'[{source.n}] score={source.score:.4f}  type={source.type}  role={source.section_role}')
        print(f'    {source.citation()}')
        print()
        print(source.text if args.full else source.text[:700])
        print()


if __name__ == '__main__':
    main()

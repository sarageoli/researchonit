"""Rebuild the vector index from already-parsed documents (no Docling).

    uv run python -m scripts.reindex                       # all papers -> scientific_chunks_v2
    uv run python -m scripts.reindex --article A-mem       # one paper
    uv run python -m scripts.reindex --summaries-only      # only migrate summaries

For every ``output/<source>/<doc>/processed/document.json`` it
  1. upgrades the JSON in place (doc_id, PDF content hash, paper metadata,
     section path/role, recovered captions, no inline base64 images),
  2. embeds it into the target chunk collection (cosine space), skipping
     papers already there with the same chunking settings and exact PDF
     duplicates,
then migrates existing summaries from the old summary collection (deduped per
paper + kind, re-keyed by doc_id, re-embedded) and saves them as
``processed/summaries/<kind>.json``. The source collections are left as is.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import time
from pathlib import Path
from typing import Any, Dict, List

from .doc_structure import (
    collect_artifacts,
    extract_paper_metadata,
    pdf_sha256,
    section_paths,
    section_roles,
    strip_inline_images,
    structure_signature,
)
from .embedding_stage import (
    MODEL_NAME,
    load_document,
    process_document,
)
from .keyword_index import get_index as get_keyword_index
from .manifest_manager import ManifestManager
from .pipeline_log import Ansi, style
from .summarization import (
    load_summary_json,
    save_summary_json,
    summary_chroma_record,
    write_summary_status,
)
from .vectorstore import (
    DEFAULT_CHROMA_DIR,
    embedding_signature,
    encode_embeddings,
    get_client,
    get_collection,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / 'output'
# Re-index targets are explicit (not read from .env, which may still point
# at the old collection / chunking settings).
TARGET_COLLECTION = 'scientific_chunks_v2'
TARGET_SUMMARY_COLLECTION = 'document_summaries_v2'
SOURCE_COLLECTIONS = ('scientific_chunks', 'document_summaries')
REINDEX_CHUNK_SIZE = 1200
REINDEX_CHUNK_OVERLAP = 150
REINDEX_BATCH_SIZE = 8
# Old records were keyed by document.json "title" (the PDF stem); new ones by doc_id.
TITLE_ALIASES: Dict[str, str] = {}


def find_documents(output_dir: Path, selectors: List[str] | None) -> List[Path]:
    paths = sorted(output_dir.glob('*/*/processed/document.json'))
    if selectors:
        paths = [p for p in paths if any(fnmatch.fnmatch(p.parent.parent.name.lower(), s.lower()) for s in selectors)]
    return paths


def upgrade_document_json(path: Path) -> Dict[str, Any] | None:
    """Bring an old document.json to the current format. Returns it, or
    None for failed conversions."""
    document = json.loads(path.read_text(encoding='utf-8'))
    if document.get('status') == 'error' or not document.get('chunks'):
        return None
    article_dir = path.parent.parent
    changed = strip_inline_images(document)

    if not document.get('doc_id'):
        document['doc_id'] = article_dir.name
        changed = True
    if not document.get('content_hash'):
        pdf = Path(document.get('local_path') or document.get('source') or '')
        if pdf.suffix.lower() == '.pdf' and pdf.exists():
            document['content_hash'] = pdf_sha256(pdf)
            changed = True

    chunks_file = article_dir / 'extracted' / 'chunks.json'
    raw_chunks = json.loads(chunks_file.read_text(encoding='utf-8')) if chunks_file.exists() else []
    if raw_chunks:
        for chunk, crumb, role in zip(document['chunks'], section_paths(raw_chunks), section_roles(raw_chunks)):
            if chunk.get('path') != crumb or chunk.get('role') != role:
                chunk['path'], chunk['role'] = crumb, role
                changed = True

    md_path = article_dir / 'extracted' / 'article.md'
    article_md = md_path.read_text(encoding='utf-8') if md_path.exists() else ''
    if not document.get('metadata'):
        document['metadata'] = extract_paper_metadata(document['doc_id'], raw_chunks, article_md)
        changed = True

    artifacts = collect_artifacts(document, raw_chunks, article_md)
    for kind in ('tables', 'figures'):
        for record, artifact in zip(document.get(kind, []), artifacts[kind]):
            if not record.get('captions') and artifact['caption']:
                record['captions'] = [artifact['caption']]
                changed = True

    if changed:
        path.write_text(json.dumps(document, ensure_ascii=False, indent=2), encoding='utf-8')
    return document


def already_indexed(path: Path, collection: str, chunk_size: int, chunk_overlap: int, content_hash: str | None,
                    structure: str) -> bool:
    status_path = path.parent / 'embedding_status.json'
    if not status_path.exists():
        return False
    status = json.loads(status_path.read_text(encoding='utf-8'))
    return (
        status.get('collection') == collection
        and status.get('chunk_size') == chunk_size
        and status.get('chunk_overlap') == chunk_overlap
        and status.get('content_hash') == content_hash
        and status.get('structure') == structure
        and status.get('embedding_model') == embedding_signature()
    )


def reindex_chunks(args, paths: List[Path]) -> Dict[str, str]:
    """Embed every document; returns {doc_id: document.json path}."""
    seen_hashes: Dict[str, str] = {}
    indexed: Dict[str, str] = {}
    titles: Dict[str, str] = {}
    started = time.monotonic()
    for index, path in enumerate(paths, start=1):
        doc_name = path.parent.parent.name
        prefix = style(f'[{index}/{len(paths)}]', Ansi.DIM)
        document = upgrade_document_json(path)
        if document is None:
            print(f'{prefix} {doc_name}: ' + style('skipped (parse error / empty)', Ansi.YELLOW))
            continue
        content_hash = document.get('content_hash')
        if content_hash and content_hash in seen_hashes:
            print(f'{prefix} {doc_name}: ' + style(f'skipped, identical PDF to {seen_hashes[content_hash]}', Ansi.YELLOW))
            continue
        if content_hash:
            seen_hashes[content_hash] = doc_name
        title_key = (document.get('metadata') or {}).get('title', '').lower()
        if title_key and title_key in titles:
            print(f'{prefix} {doc_name}: ' + style(f'note: same title as {titles[title_key]} (different PDF, kept)', Ansi.YELLOW))
        titles.setdefault(title_key, doc_name)
        indexed[document['doc_id']] = str(path)
        TITLE_ALIASES[document.get('title') or document['doc_id']] = document['doc_id']

        if args.summaries_only:
            continue
        structure = structure_signature(document['chunks'])
        if not args.force and already_indexed(path, args.collection, args.chunk_size, args.chunk_overlap, content_hash, structure):
            print(f'{prefix} {doc_name}: ' + style('already indexed', Ansi.DIM))
            continue
        doc_started = time.monotonic()
        records = process_document(
            str(path), store=True, chroma_dir=args.chroma_dir, collection_name=args.collection,
            batch_size=args.batch_size, model=args.model, chunk_size=args.chunk_size,
            chunk_overlap=args.chunk_overlap, quiet=True, force_embed=True,
        )
        print(f'{prefix} {doc_name}: ' + style(f'{len(records)} records in {time.monotonic() - doc_started:.0f}s', Ansi.GREEN))
    print(style(f'Chunk index done in {time.monotonic() - started:.0f}s', Ansi.BOLD))
    return indexed


def migrate_summaries(args, indexed: Dict[str, str]) -> None:
    """Old summary collection -> per-paper JSON files + new collection."""
    try:
        source = get_client(args.chroma_dir).get_collection(args.source_summary_collection)
        old = source.get(include=['metadatas', 'documents'])
    except Exception as exc:
        old = {'ids': [], 'metadatas': [], 'documents': []}
        print(style(f"No source summary collection '{args.source_summary_collection}' ({exc}); using JSON files only.", Ansi.YELLOW))

    latest: Dict[tuple[str, str], dict] = {}
    for metadata, text in zip(old['metadatas'], old['documents']):
        doc_id = metadata.get('doc_id') or metadata.get('document')
        doc_id = TITLE_ALIASES.get(doc_id, doc_id)
        kind = metadata.get('kind', 'structured_full')
        if doc_id not in indexed:
            continue
        current = latest.get((doc_id, kind))
        if current is None or metadata.get('generated_at', '') > current['generated_at']:
            latest[(doc_id, kind)] = {
                'doc_id': doc_id,
                'document': doc_id,
                'kind': kind,
                'raw_text': text,
                'structured': json.loads(metadata.get('structured_json') or '{}'),
                'model': metadata.get('summarization_model', ''),
                'generated_at': metadata.get('generated_at', ''),
                'sections_summarized': metadata.get('sections_summarized', 0),
            }

    # Summaries already saved as JSON (e.g. regenerated with the new schema) win.
    for doc_id, path in indexed.items():
        summaries = Path(path).parent / 'summaries'
        for json_path in summaries.glob('*.json') if summaries.exists() else []:
            stored = json.loads(json_path.read_text(encoding='utf-8'))
            latest[(doc_id, stored.get('kind', json_path.stem))] = stored

    if not latest:
        print('No summaries to migrate.')
        return
    print(f'Migrating {len(latest)} summaries (from {len(old["ids"])} source records) -> {args.summary_collection}')
    ids, texts, metadatas = [], [], []
    for (doc_id, kind), result in sorted(latest.items()):
        document = load_document(indexed[doc_id])
        result.setdefault('content_hash', document['_content_hash'])
        if load_summary_json(document, kind) is None:
            save_summary_json(document, result)
        write_summary_status(document, {**result, 'timed_out': False})
        record_id, text, metadata = summary_chroma_record(result, document)
        ids.append(record_id)
        texts.append(text)
        metadatas.append(metadata)

    embeddings = encode_embeddings(texts, batch_size=args.batch_size, model=args.model)
    collection = get_collection(args.summary_collection, args.chroma_dir)
    collection.upsert(ids=ids, embeddings=embeddings, documents=texts, metadatas=metadatas)
    print(style(f'Stored {len(ids)} summaries in {args.summary_collection}', Ansi.GREEN, Ansi.BOLD))


def update_manifest(indexed: Dict[str, str], collection: str) -> None:
    manager = ManifestManager()
    for entry in manager.entries:
        path = indexed.get(Path(entry.source).stem) or indexed.get(entry.title)
        if not path:
            continue
        document = json.loads(Path(path).read_text(encoding='utf-8'))
        content_hash = document.get('content_hash')
        if not content_hash:
            continue
        entry.data['stages']['parse']['content_hash'] = content_hash
        status_path = Path(path).parent / 'embedding_status.json'
        if status_path.exists():
            status = json.loads(status_path.read_text(encoding='utf-8'))
            if status.get('collection') == collection:
                entry.mark_embed_completed(content_hash=content_hash, chunks_count=status.get('embedded_chunks', 0),
                                           collection=collection)
    manager.save()


def main() -> None:
    parser = argparse.ArgumentParser(description='Rebuild chunk + summary collections from parsed documents.')
    parser.add_argument('--output-dir', default=str(DEFAULT_OUTPUT))
    parser.add_argument('--chroma-dir', default=DEFAULT_CHROMA_DIR)
    parser.add_argument('--collection', default=TARGET_COLLECTION)
    parser.add_argument('--summary-collection', default=TARGET_SUMMARY_COLLECTION)
    parser.add_argument('--source-summary-collection', default='document_summaries')
    parser.add_argument('--article', action='append', dest='articles', help='doc_id or glob; repeatable')
    parser.add_argument('--limit', type=int, default=None)
    parser.add_argument('--chunk-size', type=int, default=REINDEX_CHUNK_SIZE)
    parser.add_argument('--chunk-overlap', type=int, default=REINDEX_CHUNK_OVERLAP)
    parser.add_argument('--batch-size', type=int, default=REINDEX_BATCH_SIZE)
    parser.add_argument('--model', default=MODEL_NAME)
    parser.add_argument('--force', action='store_true', help='Re-embed even if already indexed with these settings.')
    parser.add_argument('--summaries-only', action='store_true')
    parser.add_argument('--skip-summaries', action='store_true')
    parser.add_argument('--allow-in-place', action='store_true',
                        help='Allow writing into the legacy collections (destroys the old index for these papers).')
    args = parser.parse_args()
    if not args.allow_in_place and {args.collection, args.summary_collection} & set(SOURCE_COLLECTIONS):
        parser.error(f'Refusing to write into legacy collections {SOURCE_COLLECTIONS}; pass --allow-in-place to do so.')

    paths = find_documents(Path(args.output_dir), args.articles)[: args.limit]
    if not paths:
        raise SystemExit('No processed documents found.')
    print(style(f'Re-indexing {len(paths)} document(s) -> {args.collection} '
                f'(chunk {args.chunk_size}/{args.chunk_overlap}, batch {args.batch_size})', Ansi.CYAN, Ansi.BOLD))
    indexed = reindex_chunks(args, paths)
    if not args.skip_summaries:
        migrate_summaries(args, indexed)
    if not args.summaries_only:
        update_manifest(indexed, args.collection)
        # Papers stored in this run are already in the keyword index; this
        # picks up any that were embedded before it existed.
        added, removed = get_keyword_index(args.chroma_dir).sync(
            args.collection, get_collection(args.collection, args.chroma_dir))
        print(style(f'Keyword index: +{added} / -{removed} records', Ansi.DIM))


if __name__ == '__main__':
    main()

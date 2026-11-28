from __future__ import annotations

import argparse
import json
import re
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional
import logging

import bibtexparser
import requests
from bibtexparser.bparser import BibTexParser
from bibtexparser.customization import convert_to_unicode
from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption

from .pdf_helpers import (
    chunk_elements_by_section,
    caption_texts,
    generate_markdown_document,
    label_value,
    make_json_serializable,
    provenance_pages,
    safe_filename,
    serialize_element,
)
from .doc_structure import (
    extract_paper_metadata,
    figure_captions_from_markdown,
    pdf_sha256,
    section_paths,
    section_roles,
    table_caption,
)
from .pdf_images import extract_image_metadata
from .pdf_tables import extract_table_metadata, table_item_to_markdown
from . import model_catalog
from .facets import ensure_facets, ingest_enabled as facets_ingest_enabled, scan_mentions
from .embedding_stage import (
    Ansi,
    DailyQuotaExceeded,
    style,
    free_embedding_memory,
    log_pipeline_event,
    process_document,
    available_summary_kinds,
    DEFAULT_COLLECTION,
    DEFAULT_SUMMARY_COLLECTION,
    DEFAULT_SUMMARY_KIND,
    DEFAULT_SUMMARY_ARCHITECTURE,
    MODEL_NAME as DEFAULT_EMBEDDING_MODEL,
    OLLAMA_BASE_URL as DEFAULT_OLLAMA_BASE_URL,
    OPENROUTER_BASE_URL as DEFAULT_SUMMARY_BASE_URL,
    SUMMARIZATION_MODEL_NAME as DEFAULT_SUMMARY_MODEL,
    SUMMARY_MAP_CHUNK_SIZE as DEFAULT_SUMMARY_CHUNK_SIZE,
    SUMMARY_MAP_CHUNK_OVERLAP as DEFAULT_SUMMARY_CHUNK_OVERLAP,
    SUMMARY_NUM_CTX as DEFAULT_SUMMARY_NUM_CTX,
    SUMMARY_TIMEOUT_SECONDS as DEFAULT_SUMMARY_TIMEOUT,
)
from .manifest_manager import ManifestManager, ManifestEntry
from .pipeline_helper import settings_from_namespace

import kb.config  # noqa: E402,F401  (loads .env)
from kb.config import library_dir  # noqa: E402
from kb.catalog import default_path as default_catalog_path  # noqa: E402
from kb.paths import here  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE_DIR = library_dir()  # LIBRARY_DIR, default bib/articles
def _default_bib() -> Path:
    """BIB_PATH, else the first .bib file in bib/zotero_bib/ (a Zotero export)."""
    import os

    if os.getenv('BIB_PATH'):
        return Path(os.environ['BIB_PATH']).expanduser()
    found = sorted((ROOT / 'bib' / 'zotero_bib').glob('*.bib'))
    return found[0] if found else ROOT / 'bib' / 'zotero_bib' / 'library.bib'


DEFAULT_BIB_PATH = _default_bib()
DEFAULT_OUTPUT_DIR = ROOT / 'output'
DEFAULT_STATE_FILE = ROOT / 'static' / 'json' / 'processed_entries.json'


def discover_entries(source: Path | str, source_type: str) -> List[Dict[str, Any]]:
    source_path = Path(source).expanduser().resolve()
    entries: List[Dict[str, Any]] = []
    if source_type == 'folder':
        for pdf_path in sorted(source_path.rglob('*.pdf')):
            if pdf_path.is_file():
                entries.append({
                    'source': str(pdf_path),
                    'source_type': 'file',
                    'title': pdf_path.stem,
                    'status': 'pending',
                })
    elif source_type == 'bib':
        parser = BibTexParser(common_strings=True)
        parser.customization = convert_to_unicode # type: ignore
        with open(source_path, 'r', encoding='utf-8') as handle:
            bib_db = bibtexparser.load(handle, parser=parser)
        for entry in bib_db.entries:
            raw_file = entry.get('file', '')
            local_path = ''
            for candidate in re.split(r';|,', raw_file):
                candidate = candidate.strip()
                if candidate.startswith('PDF:'):
                    local_path = candidate[len('PDF:'):]
                    if ':application/pdf' in local_path:
                        local_path = local_path.split(':application/pdf', 1)[0]
                    break
            local_path = local_path.strip().strip('"').strip("'")
            resolved_path = ''
            if local_path and Path(local_path).exists():
                resolved_path = str(Path(local_path).expanduser().resolve())

            url = entry.get('url', '').strip()
            publisher = entry.get('publisher', '').strip()
            if publisher and 'arxiv' in publisher.lower() and url:
                url = re.sub(r'/abs/', '/pdf/', url, flags=re.IGNORECASE)

            source_value = url or resolved_path or local_path or ''
            source_type_value = 'url' if url else 'file' if resolved_path else 'unknown'
            if not source_value:
                continue
            entries.append({
                'source': source_value,
                'source_type': source_type_value,
                'title': entry.get('title', 'Untitled'),
                'local_path': resolved_path or local_path,
                'status': 'pending',
            })
    return entries


def build_manifest(source_path: Path | str, manifest_path: Path | str, source_type: str) -> ManifestManager:
    """Build or update the manifest from discovered entries."""
    source = Path(source_path).expanduser().resolve()
    entries = discover_entries(source, source_type)
    
    # Load existing manifest or create new one
    manager = ManifestManager(manifest_path)
    
    # Add new entries that aren't already in the manifest
    # An entry recorded with another copy's path (a moved or copied project)
    # is the same PDF, not a new one.
    existing_sources = {e.source for e in manager.entries} | {here(e.source) for e in manager.entries}
    for entry in entries:
        if entry['source'] not in existing_sources:
            manager.add_entry(
                source=entry['source'],
                source_type=entry.get('source_type', 'file'),
                title=entry.get('title', Path(entry['source']).stem),
            )
    
    manager.save()
    return manager


def download_pdf(source: str) -> Path:
    with tempfile.NamedTemporaryFile(suffix='.pdf', delete=False) as handle:
        response = requests.get(source, timeout=60)
        response.raise_for_status()
        handle.write(response.content)
        return Path(handle.name)


def page_elements(page: Any) -> List[Dict[str, Any]]:
    elements: List[Dict[str, Any]] = []
    for element in getattr(page.assembled, 'body', []) or []:
        serialized = serialize_element(element, page_no=getattr(page, 'page_no', None))
        if serialized['type'] == 'TableItem':
            serialized['table_metadata'] = extract_table_metadata(element)
        if serialized['type'] == 'PictureItem':
            serialized['image_metadata'] = extract_image_metadata(element)
        elements.append(serialized)
    return elements


def make_docling_converter(do_ocr: bool = False, figures: bool = True) -> DocumentConverter:
    """Docling converter tuned for born-digital papers.

    OCR is off by default: arXiv/conference PDFs carry a text layer, and OCR
    is the slowest Docling stage. Pass do_ocr=True for scanned PDFs.
    """
    pipeline_options = PdfPipelineOptions()
    pipeline_options.do_ocr = do_ocr
    pipeline_options.generate_picture_images = figures
    pipeline_options.accelerator_options = AcceleratorOptions(device=AcceleratorDevice.AUTO)
    return DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
        }
    )


def status_value(result: Any) -> str:
    status = getattr(result, 'status', None)
    return str(getattr(status, 'value', status or 'unknown'))


def relpath(path: Path, base: Path) -> str:
    return path.relative_to(base).as_posix()


def item_text(item: Any) -> str:
    return str(getattr(item, 'text', '') or '').strip()


def element_record(
    item: Any,
    kind: str,
    index: int,
    article_dir: Path,
    asset_path: Optional[Path] = None,
    text: Optional[str] = None,
    doc: Any = None,
) -> Dict[str, Any]:
    record: Dict[str, Any] = {
        'id': f'{kind}-{index}',
        'type': kind,
        'docling_type': type(item).__name__,
        'docling_ref': getattr(item, 'self_ref', None),
        'label': label_value(item),
        'pages': provenance_pages(item),
        'captions': caption_texts(item, doc),
    }
    if text:
        record['text'] = text
    if asset_path is not None:
        record['path'] = relpath(asset_path, article_dir)
    return record


def save_table_asset(item: Any, doc: Any, tables_dir: Path, table_index: int) -> tuple[Path, str]:
    table_path = tables_dir / f'table{table_index}.md'
    markdown = table_item_to_markdown(item, doc=doc).strip()
    if not markdown:
        captions = caption_texts(item, doc)
        markdown = '\n'.join(captions).strip()
    table_path.write_text(markdown + '\n', encoding='utf-8')
    return table_path, markdown


def save_figure_asset(item: Any, doc: Any, figures_dir: Path, figure_index: int) -> Optional[Path]:
    get_image = getattr(item, 'get_image', None)
    if get_image is None:
        return None
    image = get_image(doc)
    if image is None:
        return None
    figure_path = figures_dir / f'figure{figure_index}.png'
    image.save(figure_path)
    return figure_path


def build_extracted_outputs(doc: Any, article_dir: Path, figures_enabled: bool = True) -> Dict[str, Any]:
    extracted_dir = article_dir / 'extracted'
    tables_dir = extracted_dir / 'tables'
    figures_dir = extracted_dir / 'figures'
    processed_dir = article_dir / 'processed'
    for path in (extracted_dir, tables_dir, figures_dir, processed_dir):
        path.mkdir(parents=True, exist_ok=True)

    article_md_path = extracted_dir / 'article.md'
    article_md = doc.export_to_markdown()
    article_md_path.write_text(article_md, encoding='utf-8')

    chunks: List[Dict[str, Any]] = []
    tables: List[Dict[str, Any]] = []
    figures: List[Dict[str, Any]] = []
    current_chunk: Optional[Dict[str, Any]] = None
    section_counter = 0
    table_counter = 0
    figure_counter = 0

    def start_chunk(title: str, pages: List[int]) -> Dict[str, Any]:
        nonlocal section_counter
        section_counter += 1
        return {
            'id': f'chunk-{section_counter}',
            'title': title or 'Untitled Section',
            'pages': pages[:],
            'text': '',
            'tables': [],
            'figures': [],
            'docling_refs': [],
        }

    for item, _level in doc.iterate_items():
        label = label_value(item)
        pages = provenance_pages(item)

        if label == 'section_header':
            if current_chunk is not None:
                current_chunk['text'] = current_chunk['text'].strip()
                chunks.append(current_chunk)
            current_chunk = start_chunk(item_text(item), pages)
            current_chunk['docling_refs'].append(getattr(item, 'self_ref', None))
            continue

        if current_chunk is None:
            current_chunk = start_chunk('Front Matter', pages)

        for page_no in pages:
            if page_no not in current_chunk['pages']:
                current_chunk['pages'].append(page_no)

        docling_ref = getattr(item, 'self_ref', None)
        if docling_ref is not None:
            current_chunk['docling_refs'].append(docling_ref)

        if label == 'table':
            table_counter += 1
            table_path, table_markdown = save_table_asset(item, doc, tables_dir, table_counter)
            table_record = element_record(item, 'table', table_counter, article_dir, table_path, text=table_markdown, doc=doc)
            if not table_record['captions']:
                recovered = table_caption(table_record)
                table_record['captions'] = [recovered] if recovered else []
            tables.append(table_record)
            current_chunk['tables'].append(table_record['id'])
            if table_record['captions']:
                current_chunk['text'] += '\n\n' + '\n'.join(table_record['captions'])
            continue

        if label == 'picture':
            figure_counter += 1
            figure_path = save_figure_asset(item, doc, figures_dir, figure_counter) if figures_enabled else None
            figure_record = element_record(item, 'figure', figure_counter, article_dir, figure_path, doc=doc)
            figure_record['image_metadata'] = make_json_serializable(extract_image_metadata(item))
            figures.append(figure_record)
            current_chunk['figures'].append(figure_record['id'])
            if figure_record['captions']:
                current_chunk['text'] += '\n\n' + '\n'.join(figure_record['captions'])
            continue

        text = item_text(item)
        if text:
            current_chunk['text'] += '\n\n' + text

    if current_chunk is not None:
        current_chunk['text'] = current_chunk['text'].strip()
        chunks.append(current_chunk)

    # Figure captions that Docling did not link to the picture item are
    # recovered from the "Figure N:" paragraph next to each image placeholder.
    recovered_captions = figure_captions_from_markdown(article_md, len(figures))
    for figure_record, caption in zip(figures, recovered_captions):
        if not figure_record['captions'] and caption:
            figure_record['captions'] = [caption]

    for chunk, path, role in zip(chunks, section_paths(chunks), section_roles(chunks)):
        chunk['path'] = path
        chunk['role'] = role

    chunks_path = extracted_dir / 'chunks.json'
    chunks_path.write_text(json.dumps(chunks, ensure_ascii=False, indent=2), encoding='utf-8')
    return {
        'article_md_path': article_md_path,
        'chunks_path': chunks_path,
        'processed_dir': processed_dir,
        'chunks': chunks,
        'tables': tables,
        'figures': figures,
        'article_md': article_md,
    }


def parse_document(
    source: str,
    output_dir: Path,
    source_type: str,
    title: str,
    converter: Optional[DocumentConverter] = None,
    manifest_entry: Optional[ManifestEntry] = None,
    figures_enabled: bool = True,
    force: bool = False,
) -> Dict[str, Any]:
    """Convert one PDF; an existing processed/document.json is reused unless ``force``."""
    output_dir.mkdir(parents=True, exist_ok=True)
    safe_title = safe_filename(title)
    article_dir = output_dir / safe_title
    extracted_dir = article_dir / 'extracted'
    processed_dir = article_dir / 'processed'
    processed_path = processed_dir / 'document.json'
    article_md_path = extracted_dir / 'article.md'
    temp_pdf_path: Optional[Path] = None
    converter = converter or make_docling_converter()
    content_hash: Optional[str] = None

    try:
        if manifest_entry:
            manifest_entry.mark_parse_in_progress()

        if processed_path.exists() and not force:
            with open(processed_path, 'r', encoding='utf-8') as handle:
                existing_document = json.load(handle)
            local_pdf = Path(source).expanduser()
            content_hash = existing_document.get('content_hash') or (
                pdf_sha256(local_pdf) if source_type == 'file' and local_pdf.exists() else None
            )
            result = {
                'title': existing_document.get('title', title),
                'source': existing_document.get('source', source),
                'source_type': existing_document.get('source_type', source_type),
                'article_dir': str(article_dir),
                'json_path': str(processed_path),
                'markdown_path': str(article_md_path),
                'chunks_path': str(extracted_dir / 'chunks.json'),
                'status': existing_document.get('status', 'existing'),
                'already_exists': True,
                'content_hash': content_hash,
            }
            if manifest_entry:
                manifest_entry.mark_parse_completed(str(processed_path), content_hash or '')
            return result

        if source_type == 'url':
            temp_pdf_path = download_pdf(source)
            input_path = temp_pdf_path
        else:
            input_path = Path(source).expanduser().resolve()
            if not input_path.exists():
                raise FileNotFoundError(f'Missing file: {input_path}')

        content_hash = pdf_sha256(input_path)
        result = converter.convert(str(input_path), raises_on_error=False)
        doc = result.document
        extracted = build_extracted_outputs(doc, article_dir, figures_enabled=figures_enabled)
        metadata = extract_paper_metadata(safe_title, extracted['chunks'], extracted['article_md'])
        document: Dict[str, Any] = {
            'doc_id': safe_title,
            'title': title,
            'content_hash': content_hash,
            'metadata': metadata,
            'source': source,
            'source_type': source_type,
            'local_path': str(input_path) if source_type == 'file' else None,
            'page_count': len(getattr(result, 'pages', [])),
            'status': status_value(result),
            'errors': make_json_serializable(getattr(result, 'errors', [])),
            'paths': {
                'article_dir': str(article_dir),
                'extracted': relpath(extracted_dir, article_dir),
                'article_md': relpath(extracted['article_md_path'], article_dir),
                'chunks_json': relpath(extracted['chunks_path'], article_dir),
                'processed_document': relpath(processed_path, article_dir),
            },
            'chunks': [
                {
                    'id': chunk['id'],
                    'title': chunk['title'],
                    'path': chunk['path'],
                    'role': chunk['role'],
                    'pages': chunk['pages'],
                    'text_ref': {
                        'file': relpath(extracted['chunks_path'], article_dir),
                        'json_pointer': f"/{idx}/text",
                    },
                    'tables': chunk['tables'],
                    'figures': chunk['figures'],
                    'docling_refs': chunk['docling_refs'],
                }
                for idx, chunk in enumerate(extracted['chunks'])
            ],
            'tables': extracted['tables'],
            'figures': extracted['figures'],
        }
        processed_dir.mkdir(parents=True, exist_ok=True)
        processed_path.write_text(json.dumps(document, ensure_ascii=False, indent=2), encoding='utf-8')
        result = {
            'title': title,
            'source': source,
            'source_type': source_type,
            'article_dir': str(article_dir),
            'json_path': str(processed_path),
            'markdown_path': str(article_md_path),
            'chunks_path': str(extracted['chunks_path']),
            'status': document['status'],
            'content_hash': content_hash,
        }
        if manifest_entry:
            manifest_entry.mark_parse_completed(str(processed_path), content_hash)
        return result
    except Exception as exc:
        processed_dir.mkdir(parents=True, exist_ok=True)
        extracted_dir.mkdir(parents=True, exist_ok=True)
        error_doc = {
            'title': title,
            'source': source,
            'source_type': source_type,
            'status': 'error',
            'error': str(exc),
        }
        import traceback
        print(f'Error parsing {title}: {exc}')
        traceback.print_exc()
        processed_path.write_text(json.dumps(error_doc, ensure_ascii=False, indent=2), encoding='utf-8')
        article_md_path.write_text(f'# Conversion failed\n\nSource: {source}\n\nError: {exc}\n', encoding='utf-8')
        if manifest_entry:
            manifest_entry.mark_parse_completed(str(processed_path), content_hash or '', error=str(exc))
        return {
            'title': title,
            'source': source,
            'source_type': source_type,
            'article_dir': str(article_dir),
            'json_path': str(processed_path),
            'markdown_path': str(article_md_path),
            'status': 'error',
            'error': str(exc),
        }
    finally:
        if temp_pdf_path is not None and temp_pdf_path.exists():
            temp_pdf_path.unlink(missing_ok=True)


# ----------------------------------------------------------------------
# Console interface
# ----------------------------------------------------------------------
#
# Reuses the Ansi/style helpers already defined in embedding_stage.py so
# both stages of the pipeline (parsing+embedding here, embedding+summary
# there) share one visual language instead of two competing ones.


def pipeline_banner(
    source_type: str,
    source_path: Path,
    output_dir: Path,
    total_entries: int,
    embed: bool,
    embedding_model: str,
    collection_name: str,
    summarize: bool,
    summary_kind: str,
    summary_model: str,
) -> None:
    width = 76
    title = " Article Ingestion Pipeline "
    lines = [
        f" source:      {source_type} -> {source_path}",
        f" output dir:  {output_dir}",
        f" pending:     {total_entries} document(s)",
        f" embedding:   {('yes -> ' + embedding_model + ' (collection: ' + collection_name + ')') if embed else 'no'}",
    ]
    if embed:
        lines.append(
            f" summarize:   {('yes -> ' + summary_kind + ' (model: ' + summary_model + ')') if summarize else 'no'}"
        )
    print(style("\u2554" + "\u2550" * (width - 2) + "\u2557", Ansi.CYAN))
    print(style("\u2551" + title.center(width - 2) + "\u2551", Ansi.CYAN, Ansi.BOLD))
    print(style("\u2560" + "\u2550" * (width - 2) + "\u2563", Ansi.CYAN))
    for line in lines:
        print(style("\u2551" + line.ljust(width - 2) + "\u2551", Ansi.CYAN))
    print(style("\u255a" + "\u2550" * (width - 2) + "\u255d", Ansi.CYAN))


def _document_status_line(index: int, total: int, title: str) -> None:
    counter = style(f"[{index}/{total}]", Ansi.DIM)
    print(f"\n{counter} {style(title, Ansi.BOLD)}")


def _report_parse_result(output_metadata: Dict[str, Any]) -> None:
    status = output_metadata.get('status')
    if status == 'error':
        print(style(f"  \u2717 parsing failed: {output_metadata.get('error', 'see logs for details')}", Ansi.RED))
    elif output_metadata.get('already_exists'):
        print(style("  \u21ba already parsed, reusing cached document.json", Ansi.YELLOW))
    else:
        print(style(f"  \u2713 parsed (status: {status})", Ansi.GREEN))


def _report_embedding_result(chunk_count: int, collection_name: str) -> None:
    print(style(f"  \u2713 embedded {chunk_count} chunks -> collection '{collection_name}'", Ansi.GREEN))


def _report_summary_result(summary_kind: str, summary_collection_name: str) -> None:
    print(style(f"  \u2713 summarized (kind: {summary_kind}) -> collection '{summary_collection_name}'", Ansi.GREEN))


def pipeline_summary(
    parsed: List[Dict[str, Any]],
    embed: bool,
    summarize: bool,
    elapsed_seconds: float,
) -> None:
    width = 76
    total = len(parsed)
    errors = sum(1 for item in parsed if item.get('status') == 'error')
    cached = sum(1 for item in parsed if item.get('already_exists'))
    fresh = total - errors - cached
    total_chunks = sum(item.get('embedded_chunks', 0) for item in parsed)

    print()
    print(style("\u2554" + "\u2550" * (width - 2) + "\u2557", Ansi.CYAN))
    print(style("\u2551" + " Pipeline Summary ".center(width - 2) + "\u2551", Ansi.CYAN, Ansi.BOLD))
    print(style("\u2560" + "\u2550" * (width - 2) + "\u2563", Ansi.CYAN))
    summary_lines = [
        f" documents processed: {total}",
        f" newly parsed:        {fresh}",
        f" reused (cached):     {cached}",
        f" errors:              {errors}",
    ]
    if embed:
        summary_lines.append(f" chunks embedded:     {total_chunks}")
    if summarize:
        summary_lines.append(" summaries generated: see per-document lines above / summary_status.json")
    summary_lines.append(f" elapsed:             {elapsed_seconds:.1f}s")
    for line in summary_lines:
        color = Ansi.RED if 'errors' in line and errors > 0 else Ansi.CYAN
        print(style("\u2551" + line.ljust(width - 2) + "\u2551", color))
    print(style("\u255a" + "\u2550" * (width - 2) + "\u255d", Ansi.CYAN))


def parse_pending(
    manifest_path: Path | str,
    output_dir: Path | str | None = None,
    max_files: Optional[int] = None,
    embed: bool = True,
    chroma_dir: Path | str | None = None,
    collection_name: str = DEFAULT_COLLECTION,
    embedding_batch_size: int = 4,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    ollama_url: Optional[str] = None,
    log_dir: Path | str | None = None,
    # -- optional summarization stage, forwarded to process_document --
    summarize: bool = False,
    summary_model: str = DEFAULT_SUMMARY_MODEL,
    summary_base_url: str = DEFAULT_SUMMARY_BASE_URL,
    summary_chunk_size: int = DEFAULT_SUMMARY_CHUNK_SIZE,
    summary_chunk_overlap: int = DEFAULT_SUMMARY_CHUNK_OVERLAP,
    summary_kind: str = DEFAULT_SUMMARY_KIND,
    summary_architecture: str = DEFAULT_SUMMARY_ARCHITECTURE,
    summary_collection_name: str = DEFAULT_SUMMARY_COLLECTION,
    summary_num_ctx: int = DEFAULT_SUMMARY_NUM_CTX,
    summary_timeout: Optional[float] = None,
    force_summary: bool = False,
    store_summary: bool = True,
    # On a 4GB GPU, forces an explicit VRAM hand-off between the embedding
    # model and the summarization LLM for every document in this loop --
    # see process_document()'s docstring in embedding_stage.py. Leave True
    # unless you have enough VRAM to keep both models resident.
    unload_between_stages: bool = True,
    # -- console interface controls --
    quiet: bool = False,
    verbose_embedding: bool = False,
    summarize_only: bool = False,
    export_markdown: bool = False,
    markdown_path: Optional[str] = None,
    article_selectors: Optional[List[str]] = None,
    do_ocr: bool = False,
    figures_enabled: bool = True,
    describe_figures: bool = False,
    facets: bool = False,
) -> List[Dict[str, Any]]:
    manifest_path = Path(manifest_path).expanduser().resolve()
    
    # Load manifest using ManifestManager
    manager = ManifestManager(manifest_path)
    
    output_dir = Path(output_dir or DEFAULT_OUTPUT_DIR).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    # Determine which entries need processing based on requested stages
    selected_entries = manager.select_entries(article_selectors)
    if article_selectors and not selected_entries:
        raise ValueError(f'No manifest entries matched article selector(s): {article_selectors}')

    if summarize_only:
        # Only run summarization; requires embedding to be done
        summarize = True
        pending_entries = [
            entry for entry in selected_entries
            if force_summary or not entry.is_summary_completed(summary_kind)
        ] if article_selectors else manager.get_pending_summarize(summary_kind, force=force_summary)
    elif summarize and (force_summary or summary_kind not in [s.get('kind') for e in manager.entries for s in e.get_all_summaries()]):
        pending_entries = manager.get_entries_needing_work(
            parse=not summarize_only,
            embed=embed,
            summarize=summarize,
            summary_kind=summary_kind,
            force_summary=force_summary,
        )
    elif embed:
        # Run both parse and embed (and optionally summarize)
        pending_entries = manager.get_pending_parse()
    else:
        # Parse only
        pending_entries = manager.get_pending_parse()

    if article_selectors and not summarize_only:
        pending_entries = selected_entries

    total_to_process = len(pending_entries) if max_files is None else min(max_files, len(pending_entries))

    if not quiet:
        pipeline_banner(
            source_type='manifest',
            source_path=manifest_path,
            output_dir=output_dir,
            total_entries=total_to_process,
            embed=embed and not summarize_only,
            embedding_model=embedding_model,
            collection_name=collection_name,
            summarize=summarize,
            summary_kind=summary_kind,
            summary_model=summary_model,
        )

    converter = make_docling_converter(do_ocr=do_ocr, figures=figures_enabled)
    parsed: List[Dict[str, Any]] = []
    start_time = time.monotonic()
    interrupted = False
    facets_changed: List[Path] = []

    for idx, entry in enumerate(pending_entries):
        if max_files is not None and len(parsed) >= max_files:
            break

        title = entry.title
        doc_start = time.monotonic()
        if not quiet:
            _document_status_line(idx + 1, total_to_process, title)

        try:
            output_metadata = {}

            # ---- stage 1: parse (skip if already done or if summarize_only) ----
            if not summarize_only and not entry.is_parse_completed():
                if not quiet:
                    print(style("  → parsing (Docling)…", Ansi.DIM))
                output_metadata = parse_document(
                    entry.source,
                    output_dir,
                    entry.source_type,
                    title,
                    converter=converter,
                    manifest_entry=entry,
                    figures_enabled=figures_enabled,
                )
                log_pipeline_event(
                    output_metadata.get('title', title),
                    'parsing_completed',
                    f"status={output_metadata.get('status')} document_json={output_metadata.get('json_path')}",
                    log_dir,
                )
                if not quiet:
                    _report_parse_result(output_metadata)
            elif entry.is_parse_completed():
                # Reuse parsed document
                safe_title = safe_filename(title)
                article_dir = output_dir / safe_title
                processed_path = article_dir / 'processed' / 'document.json'
                parse_content_hash = entry.get_parse_content_hash()
                output_metadata = {
                    'title': title,
                    'source': entry.source,
                    'source_type': entry.source_type,
                    'article_dir': str(article_dir),
                    'json_path': str(processed_path),
                    'markdown_path': str(article_dir / 'extracted' / 'article.md'),
                    'chunks_path': str(article_dir / 'extracted' / 'chunks.json'),
                    'status': 'success',
                    'already_exists': True,
                    'content_hash': parse_content_hash,
                }
                if not quiet:
                    print(style("  ✓ parse already completed, reusing", Ansi.YELLOW))

            # ---- stage 2+3: embed (+ optional summarization) ----
            if embed and not summarize_only and output_metadata.get('status') != 'error':
                if not quiet:
                    stages = "embedding" + (" → extracting" if summarize else "")
                    print(style(f"  → {stages}…", Ansi.DIM))
                records = process_document(
                    output_metadata['json_path'],
                    store=True,
                    chroma_dir=str(chroma_dir or (ROOT / 'vector_db' / 'chroma')),
                    collection_name=collection_name,
                    batch_size=embedding_batch_size,
                    model=embedding_model,
                    ollama_url=ollama_url,
                    log_dir=log_dir,
                    quiet=not verbose_embedding,
                    summarize=summarize,
                    summary_model=summary_model,
                    summary_base_url=summary_base_url,
                    summary_chunk_size=summary_chunk_size,
                    summary_chunk_overlap=summary_chunk_overlap,
                    summary_kind=summary_kind,
                    summary_architecture=summary_architecture,
                    summary_collection_name=summary_collection_name,
                    summary_num_ctx=summary_num_ctx,
                    summary_timeout=summary_timeout,
                    force_summary=force_summary,
                    store_summary=store_summary,
                    unload_between_stages=unload_between_stages,
                    summarize_only=False,
                    export_markdown=export_markdown,
                    markdown_path=markdown_path,
                    manifest_entry=entry,
                    describe_figures=describe_figures,
                )
                output_metadata['embedded_chunks'] = len(records)
                if not quiet:
                    _report_embedding_result(len(records), collection_name)
                    if summarize:
                        _report_summary_result(summary_kind, summary_collection_name)
                free_embedding_memory()
            elif summarize_only:
                # Run summarization only on already-embedded documents
                # Get the parsed document path from manifest or construct it
                if output_metadata and 'json_path' in output_metadata:
                    json_path = output_metadata['json_path']
                elif entry.get_parse_output_path():
                    json_path = entry.get_parse_output_path()
                else:
                    json_path = str(output_dir / safe_filename(title) / 'processed' / 'document.json')
                
                if not quiet:
                    print(style("  → extracting (summarization only)…", Ansi.DIM))
                records = process_document(
                    json_path, # type: ignore
                    store=True,
                    chroma_dir=str(chroma_dir or (ROOT / 'vector_db' / 'chroma')),
                    collection_name=collection_name,
                    batch_size=embedding_batch_size,
                    model=embedding_model,
                    ollama_url=ollama_url,
                    log_dir=log_dir,
                    quiet=not verbose_embedding,
                    summarize=True,
                    summary_model=summary_model,
                    summary_base_url=summary_base_url,
                    summary_chunk_size=summary_chunk_size,
                    summary_chunk_overlap=summary_chunk_overlap,
                    summary_kind=summary_kind,
                    summary_architecture=summary_architecture,
                    summary_collection_name=summary_collection_name,
                    summary_num_ctx=summary_num_ctx,
                    summary_timeout=summary_timeout,
                    force_summary=force_summary,
                    store_summary=store_summary,
                    unload_between_stages=unload_between_stages,
                    summarize_only=True,
                    export_markdown=export_markdown,
                    markdown_path=markdown_path,
                    manifest_entry=entry,
                    describe_figures=describe_figures,
                )
                if not quiet and records:
                    _report_summary_result(summary_kind, summary_collection_name)
                free_embedding_memory()

            # ---- stage 4: corpus inventory facets (independent of embedding) ----
            facets_json = output_metadata.get('json_path') or entry.get_parse_output_path()
            if facets and output_metadata.get('status') != 'error' and facets_json and Path(facets_json).is_file():
                if not quiet:
                    print(style("  → inventory facets…", Ansi.DIM))
                try:
                    facet_status, _ = ensure_facets(facets_json, log_dir=Path(log_dir) if log_dir else None)
                    if facet_status == 'extracted':
                        facets_changed.append(Path(facets_json))
                    if not quiet:
                        print(style(f"  ✓ inventory facets {facet_status}", Ansi.DIM))
                except DailyQuotaExceeded:
                    raise
                except Exception as exc:  # the inventory is optional: never fail the paper over it
                    log_pipeline_event(str(title), 'facets_failed', str(exc)[:300], log_dir, level=logging.WARNING)
                    if not quiet:
                        print(style(f"  ⚠ inventory facets failed: {str(exc)[:160]}", Ansi.YELLOW))

        except DailyQuotaExceeded as exc:
            # Free-tier daily quota used up: every further call would fail too.
            interrupted = True
            manager.save()
            if not quiet:
                print(style(f"\n  ⚠ {exc}\n  Stopping; re-run later to resume.", Ansi.YELLOW, Ansi.BOLD))
            log_pipeline_event(str(title), 'pipeline_quota_exhausted', str(exc)[:300], log_dir, level=logging.WARNING)
            break
        except KeyboardInterrupt:
            # Ctrl+C: stop cleanly. The current document's partial work is
            # discarded (not marked done), so a re-run resumes from it.
            interrupted = True
            if not quiet:
                print(style(f"\n  ⚠ interrupted during '{title}' — stopping after {time.monotonic() - doc_start:.0f}s.", Ansi.YELLOW, Ansi.BOLD))
            log_pipeline_event(str(title), 'pipeline_interrupted', 'KeyboardInterrupt; stopping loop', log_dir, level=logging.WARNING)
            break
        except Exception as exc:
            # Never let one bad document kill the whole batch; log and continue.
            output_metadata = {'title': title, 'source': entry.source, 'status': 'error', 'error': str(exc)}
            if not quiet:
                print(style(f"  ✗ failed: {exc}", Ansi.RED))
            log_pipeline_event(str(title), 'pipeline_document_failed', f'error={exc}', log_dir, level=logging.ERROR)

        if not quiet:
            print(style(f"  ✓ done in {time.monotonic() - doc_start:.0f}s", Ansi.DIM))

        parsed.append(output_metadata)
        manager.save()

    if facets_changed:
        # One incremental mention scan per batch (no LLM, seconds).
        added = scan_mentions(changed=facets_changed)
        log_pipeline_event('inventory', 'mentions_scanned', f'papers={len(facets_changed)} added={added}', log_dir)
        if not quiet:
            print(style(f"Inventory: {len(facets_changed)} paper(s) extracted; mentions added {added}", Ansi.DIM))

    if not quiet:
        pipeline_summary(parsed, embed=embed, summarize=summarize, elapsed_seconds=time.monotonic() - start_time)
        if interrupted:
            print(style("Run interrupted — re-run the same command to resume from the remaining documents.", Ansi.YELLOW))

    return parsed


def prompt_source() -> tuple[str, Path]:
    print('Choose source:')
    print('1) Folder of PDFs under bib/articles')
    print('2) Zotero BibTeX file (BIB_PATH, default: the .bib file in bib/zotero_bib/)')
    choice = input('Enter 1 or 2: ').strip()
    if choice == '1':
        return 'folder', DEFAULT_SOURCE_DIR
    if choice == '2':
        return 'bib', DEFAULT_BIB_PATH
    raise ValueError('Invalid choice')


def main() -> None:
    parser = argparse.ArgumentParser(
        description='Parse PDFs into JSON and Markdown using Docling, embed the chunks, and optionally generate a '
                     'structured map-reduce summary -- for future RAG and summarization workflows.'
    )
    parser.add_argument('--source-type', choices=['folder', 'bib'], default='folder')
    parser.add_argument('--source-path', default=None)
    parser.add_argument('--manifest-path', default=None,
                        help='Stage tracking database (default: DATA_DIR/catalog.db; a .json path uses the .db next to it).')
    parser.add_argument('--output-dir', default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument('--limit', type=int, default=None, help='Only parse this many pending documents for testing.')
    parser.add_argument(
        '--article', dest='article_selectors', action='append',
        help='Process a specific article even when stages are complete. Matches title, filename, source, or * wildcard; repeat for multiple articles.',
    )
    parser.add_argument('--skip-embedding', action='store_true', help='Parse only; do not run the per-document embedding stage.')
    parser.add_argument('--ocr', action='store_true', help='Enable Docling OCR (only needed for scanned PDFs; much slower).')
    parser.add_argument('--no-figures', action='store_true', help='Do not render/save figure PNGs (faster parsing).')
    parser.add_argument('--describe-figures', action='store_true',
                        help='Describe key figures with SUMMARY_VISION_MODEL (OpenRouter) and feed them to the summary.')
    parser.add_argument('--facets', action=argparse.BooleanOptionalAction, default=facets_ingest_enabled(),
                        help='Extract benchmarks/attacks/defenses/metrics/baselines for the corpus inventory '
                             '(one LLM call per new paper; default from INGEST_FACETS, on unless set to false).')
    parser.add_argument('--chroma-dir', default=str(ROOT / 'vector_db' / 'chroma'))
    parser.add_argument('--collection', default=DEFAULT_COLLECTION)
    parser.add_argument('--embedding-batch-size', type=int, default=4)
    parser.add_argument('--embedding-model', default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument('--ollama-url', default=None)
    parser.add_argument('--log-dir', default=str(ROOT / 'logs'))

    # -- optional summarization flags, mirroring embedding_stage's CLI --
    parser.add_argument(
        '--summarize', action='store_true',
        help='Also generate a summary of each newly embedded article.',
    )
    parser.add_argument(
        '--summary-architecture', choices=['map_reduce', 'full_context'], default=DEFAULT_SUMMARY_ARCHITECTURE,
        help='Summary strategy: full_context (OpenRouter, one prompt with the whole paper + tables/figures) or map_reduce (local Ollama).',
    )
    parser.add_argument('--summary-model', default=DEFAULT_SUMMARY_MODEL, type=model_catalog.summary_model_arg,
                        help='LLM for the summary pass: a catalog alias (flash, flash-lite, nemotron, ...) or a provider:model ref.')
    parser.add_argument('--list-models', action=model_catalog.ListModelsAction,
                        help='Show the recommended models for summaries and figure descriptions, then exit.')
    parser.add_argument('--summary-base-url', default=DEFAULT_SUMMARY_BASE_URL, help='Base URL for the chosen summary backend; full_context must use the remote OpenRouter URL.')
    parser.add_argument(
        '--summary-chunk-size', type=int, default=DEFAULT_SUMMARY_CHUNK_SIZE,
        help=f'Max characters per summarization "section" (default {DEFAULT_SUMMARY_CHUNK_SIZE}).',
    )
    parser.add_argument('--summary-chunk-overlap', type=int, default=DEFAULT_SUMMARY_CHUNK_OVERLAP)
    parser.add_argument(
        '--summary-kind', default=DEFAULT_SUMMARY_KIND, choices=available_summary_kinds(),
        help=(
            "Shape of the generated summary: 'structured_full' (default, most detailed), "
            "'brief', 'bullet_points', 'technical', 'layman', or 'narrative' (plain prose, no schema)."
        ),
    )
    parser.add_argument('--summary-collection', default=DEFAULT_SUMMARY_COLLECTION)
    parser.add_argument(
        '--no-store-summary', action='store_true',
        help='Generate the summary but do not write it to Chroma.',
    )
    parser.add_argument(
        '--summary-num-ctx', type=int, default=DEFAULT_SUMMARY_NUM_CTX,
        help=(
            f'Ollama context window (KV cache) size for the summarization model (default {DEFAULT_SUMMARY_NUM_CTX}). '
            'Lower this if you still see VRAM pressure on a 4GB card.'
        ),
    )
    parser.add_argument(
        '--summary-timeout', type=int, default=0,
        help='Wall-clock cap in seconds for one document summary; 0 disables the cap.',
    )
    parser.add_argument(
        '--no-unload-between-stages', action='store_true',
        help=(
            'Skip explicitly unloading the embedding/summarization models between stages for every document. '
            'Only use this if you have enough VRAM to keep both resident (i.e. not on a 4GB card).'
        ),
    )

    # -- console interface controls --
    parser.add_argument(
        '--quiet', action='store_true',
        help='Suppress the pipeline banner/status interface (logs are still written).',
    )
    parser.add_argument(
        '--verbose-embedding', action='store_true',
        help="Also show embedding_stage's own per-document banner/progress (normally kept quiet to avoid duplicate output).",
    )
    parser.add_argument(
        '--summarize-only', action='store_true',
        help=(
            'Run ONLY the summarization stage, and only if the document is already '
            'embedded in the chunk collection (matched by content hash, not filename). '
            'Never re-parses or re-embeds. Implies --summarize.'
        ),
    )
    parser.add_argument(
        '--force-summary', action='store_true',
        help='Regenerate the selected summary even if the same kind was already completed for this document.',
    )
    parser.add_argument(
        '--export-md', nargs='?', const='', default=None,
        metavar='PATH',
        help=(
            'Also export the extraction as Markdown. With no value, writes next to the '
            "document's processed/document.json; give a directory or file path to override."
        ),
    )

    args = parser.parse_args()
    settings = settings_from_namespace(args)
    
    if args.source_type is None and args.source_path is not None:
        source_type, source_path = prompt_source()
    else:
        source_type = args.source_type
        source_path = Path(args.source_path or (DEFAULT_SOURCE_DIR if source_type == 'folder' else DEFAULT_BIB_PATH)).expanduser().resolve()

    manifest_path = Path(args.manifest_path or default_catalog_path()).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve() / ('folder' if source_type == 'folder' else 'zotero_bib')
    
    # Build or update manifest
    manager = build_manifest(source_path, manifest_path, source_type) # type: ignore
    
    # Determine entries that need work
    if args.summarize_only:
        pending_entries = manager.get_pending_summarize(args.summary_kind, force=args.force_summary)
    else:
        pending_entries = manager.get_pending_parse()

    if settings.article_selectors:
        pending_entries = manager.select_entries(settings.article_selectors)
        if not pending_entries:
            parser.error(f'No manifest entries matched article selector(s): {settings.article_selectors}')
    
    if pending_entries:
        if not args.quiet:
            print(style(f"Found {len(pending_entries)} entries needing work.", Ansi.DIM))
        parsed = parse_pending(
            manifest_path,
            output_dir,
            max_files=args.limit,
            embed=not args.skip_embedding,
            chroma_dir=args.chroma_dir,
            collection_name=args.collection,
            embedding_batch_size=args.embedding_batch_size,
            embedding_model=args.embedding_model,
            ollama_url=args.ollama_url,
            log_dir=args.log_dir,
            summarize=args.summarize or args.summarize_only,
            summary_model=args.summary_model,
            summary_base_url=args.summary_base_url,
            summary_chunk_size=args.summary_chunk_size,
            summary_chunk_overlap=args.summary_chunk_overlap,
            summary_kind=args.summary_kind,
            summary_architecture=args.summary_architecture,
            summary_collection_name=args.summary_collection,
            summary_num_ctx=args.summary_num_ctx,
            summary_timeout=args.summary_timeout or None,
            force_summary=args.force_summary,
            store_summary=not args.no_store_summary,
            unload_between_stages=not args.no_unload_between_stages,
            quiet=args.quiet,
            verbose_embedding=args.verbose_embedding,
            summarize_only=args.summarize_only,
            export_markdown=args.export_md is not None,
            markdown_path=(args.export_md or None),
            article_selectors=settings.article_selectors,
            do_ocr=args.ocr,
            figures_enabled=not args.no_figures,
            describe_figures=args.describe_figures,
            facets=args.facets,
        )
        if not args.quiet:
            print(style(f"\nDone. Markdown, JSON, and embeddings saved under {output_dir}", Ansi.GREEN, Ansi.BOLD))
        else:
            print(f'Processed {len(parsed)} documents. Markdown, JSON, and embeddings saved under {output_dir}')
    else:
        print('No new entries to parse.')


if __name__ == '__main__':
    main()
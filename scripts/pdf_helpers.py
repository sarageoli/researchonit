from __future__ import annotations

import json
import re
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from docling_core.types.doc.document import PictureItem, TableItem


def safe_filename(title: str) -> str:
    safe = re.sub(r'[^A-Za-z0-9._-]+', '_', title).strip('_')
    return safe or 'document'


def unique_path(path: Path) -> Path:
    if not path.exists():
        return path
    for idx in range(1, 1000):
        candidate = path.with_name(f'{path.stem}_{idx}{path.suffix}')
        if not candidate.exists():
            return candidate
    raise RuntimeError(f'Unable to create unique path for {path}')


def make_json_serializable(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, bytes):
        try:
            return value.decode('utf-8')
        except Exception:
            return value.hex()
    if isinstance(value, Enum):
        return value.value
    if hasattr(value, 'model_dump'):
        return make_json_serializable(value.model_dump())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {make_json_serializable(k): make_json_serializable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [make_json_serializable(item) for item in value]
    return str(value)


def label_value(item: Any) -> Optional[str]:
    label = getattr(item, 'label', None)
    if label is None:
        return None
    return str(getattr(label, 'value', label))


def provenance_pages(item: Any) -> List[int]:
    pages: List[int] = []
    for prov in getattr(item, 'prov', []) or []:
        page_no = getattr(prov, 'page_no', None)
        if page_no is not None and page_no not in pages:
            pages.append(page_no)
    return pages


def caption_texts(item: Any, doc: Any = None) -> List[str]:
    """Caption strings of a table/picture.

    Docling stores captions as references to text items, so they must be
    resolved against the document (``item.caption_text(doc)``); reading
    ``.text`` on the reference itself always yields nothing.
    """
    if doc is not None and hasattr(item, 'caption_text'):
        try:
            text = item.caption_text(doc)
        except Exception:
            text = ''
        if text:
            return [str(text).strip()]
    captions: List[str] = []
    for caption in getattr(item, 'captions', []) or []:
        text = getattr(caption, 'text', None)
        if text:
            captions.append(str(text))
    return captions


def markdown_table_escape(value: Any) -> str:
    return str(value or '').replace('\n', ' ').replace('|', '\\|').strip()


def table_rows_to_markdown(rows: List[List[Any]]) -> str:
    if not rows:
        return ''
    width = max(len(row) for row in rows)
    normalized = [
        [markdown_table_escape(row[idx]) if idx < len(row) else '' for idx in range(width)]
        for row in rows
    ]
    header = normalized[0]
    separator = ['---'] * width
    body = normalized[1:]
    lines = [
        '| ' + ' | '.join(header) + ' |',
        '| ' + ' | '.join(separator) + ' |',
    ]
    lines.extend('| ' + ' | '.join(row) + ' |' for row in body)
    return '\n'.join(lines) + '\n'


def serialize_element(element: Any, page_no: Optional[int] = None) -> Dict[str, Any]:
    serialized: Dict[str, Any] = {
        'type': type(element).__name__,
        'label': str(getattr(element, 'label', None)) if getattr(element, 'label', None) is not None else None,
        'captions': [getattr(caption, 'text', None) for caption in getattr(element, 'captions', [])] if hasattr(element, 'captions') else None,
    }
    if hasattr(element, 'text'):
        serialized['text'] = getattr(element, 'text')
    if hasattr(element, 'orig'):
        serialized['orig'] = getattr(element, 'orig')
    if page_no is not None:
        serialized['page_no'] = page_no
    elif hasattr(element, 'page_no'):
        serialized['page_no'] = getattr(element, 'page_no')
    if isinstance(element, TableItem):
        serialized['data'] = make_json_serializable(getattr(element, 'data', None))
    if isinstance(element, PictureItem):
        serialized['image'] = make_json_serializable(getattr(element, 'image', None))
    return serialized


def chunk_elements_by_section(elements: Iterable[Dict[str, Any]], default_title: str) -> List[Dict[str, Any]]:
    sections: List[Dict[str, Any]] = []
    current: Dict[str, Any] = {
        'title': default_title,
        'page_numbers': [],
        'content': '',
        'elements': [],
        'figures': [],
        'tables': [],
    }

    def restart_section(title: str, page_no: Optional[int]) -> Dict[str, Any]:
        return {
            'title': title.strip() or 'Untitled Section',
            'page_numbers': [page_no] if page_no is not None else [],
            'content': '',
            'elements': [],
            'figures': [],
            'tables': [],
        }

    for item in elements:
        page_no = item.get('page_no')
        if page_no is not None and page_no not in current['page_numbers']:
            current['page_numbers'].append(page_no)

        if item.get('label') == 'section_header':
            if current['content'] or current['elements'] or current['figures'] or current['tables']:
                sections.append(current)
            current = restart_section(item.get('text') or 'Untitled Section', page_no)
            continue

        if item['type'] == 'TableItem':
            current['tables'].append(item)
        elif item['type'] == 'PictureItem':
            current['figures'].append(item)
        else:
            current['elements'].append(item)

        if item.get('text'):
            current['content'] += item['text'].strip() + '\n\n'

    if current['content'] or current['elements'] or current['figures'] or current['tables']:
        sections.append(current)

    return sections


def generate_markdown_document(document: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append(f"# {document.get('title', 'Document')}\n")
    lines.append(f"- source: {document.get('source')}\n")
    if document.get('source_type'):
        lines.append(f"- source_type: {document.get('source_type')}\n")
    lines.append('')

    for section in document.get('sections', []):
        lines.append(f"## {section.get('title', 'Untitled Section')}")
        if section.get('page_numbers'):
            page_list = ', '.join(str(p) for p in section['page_numbers'])
            lines.append(f"_Pages: {page_list}_\n")

        if section.get('content'):
            lines.append(section['content'].strip())
            lines.append('')

        if section.get('figures'):
            lines.append('### Figures')
            for fig in section['figures']:
                caption = '; '.join([caption for caption in fig.get('captions', []) if caption]) or 'No caption'
                lines.append(f"- {fig.get('type')} (page {fig.get('page_no', '?')}): {caption}")
            lines.append('')

        if section.get('tables'):
            lines.append('### Tables')
            for table in section['tables']:
                caption = '; '.join([caption for caption in table.get('captions', []) if caption]) or 'No caption'
                lines.append(f"- {table.get('type')} (page {table.get('page_no', '?')}): {caption}")
            lines.append('')

    return '\n'.join(lines).strip() + '\n'


@dataclass
class SimpleSerializer:
    data: Any

    def to_json(self) -> str:
        return json.dumps(make_json_serializable(self.data), ensure_ascii=False, indent=2)

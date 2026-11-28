from __future__ import annotations

from typing import Any, Dict, List

from docling_core.types.doc.document import TableItem

from .pdf_helpers import table_rows_to_markdown


def extract_table_metadata(table_item: TableItem) -> Dict[str, Any]:
    data = getattr(table_item, 'data', None)
    metadata: Dict[str, Any] = {
        'type': type(table_item).__name__,
        'label': str(getattr(table_item, 'label', None)) if getattr(table_item, 'label', None) is not None else None,
        'captions': [getattr(caption, 'text', None) for caption in getattr(table_item, 'captions', [])],
        'rows': [],
        'num_rows': None,
        'num_cols': None,
    }

    if data is None:
        return metadata

    metadata['num_rows'] = getattr(data, 'num_rows', None)
    metadata['num_cols'] = getattr(data, 'num_cols', None)

    rows: List[List[str]] = table_data_rows(data)
    metadata['rows'] = rows
    return metadata


def table_data_rows(data: Any) -> List[List[str]]:
    num_rows = int(getattr(data, 'num_rows', 0) or 0)
    num_cols = int(getattr(data, 'num_cols', 0) or 0)
    cells = getattr(data, 'table_cells', []) or []
    if not cells:
        return []

    if cells and isinstance(cells[0], list):
        rows: List[List[str]] = []
        for row in cells:
            row_values: List[str] = []
            for cell in row or []:
                cell_text = getattr(cell, 'text', None) or getattr(cell, 'orig', None) or ''
                row_values.append(str(cell_text).strip())
            rows.append(row_values)
        return rows

    if num_rows <= 0:
        num_rows = max((int(getattr(cell, 'end_row_offset_idx', 0) or 0) for cell in cells), default=0)
    if num_cols <= 0:
        num_cols = max((int(getattr(cell, 'end_col_offset_idx', 0) or 0) for cell in cells), default=0)

    rows = [['' for _ in range(num_cols)] for _ in range(num_rows)]
    for cell in cells:
        text = str(getattr(cell, 'text', None) or getattr(cell, 'orig', None) or '').strip()
        row_idx = int(getattr(cell, 'start_row_offset_idx', 0) or 0)
        col_idx = int(getattr(cell, 'start_col_offset_idx', 0) or 0)
        if 0 <= row_idx < num_rows and 0 <= col_idx < num_cols:
            rows[row_idx][col_idx] = text
    return rows


def table_item_to_markdown(table_item: TableItem, doc: Any = None) -> str:
    export_func = getattr(table_item, 'export_to_markdown', None)
    if export_func is not None:
        try:
            return export_func(doc=doc)
        except TypeError:
            return export_func()

    data = getattr(table_item, 'data', None)
    if data is None:
        return ''
    return table_rows_to_markdown(table_data_rows(data))

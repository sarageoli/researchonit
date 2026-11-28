from __future__ import annotations

from typing import Any, Dict, List

from docling_core.types.doc.document import PictureItem
from pathlib import Path

from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.datamodel.base_models import InputFormat
import logging


def extract_image_metadata(image_item: PictureItem) -> Dict[str, Any]:
    metadata: Dict[str, Any] = {
        'type': type(image_item).__name__,
        'label': str(getattr(image_item, 'label', None)) if getattr(image_item, 'label', None) is not None else None,
        'captions': [getattr(caption, 'text', None) for caption in getattr(image_item, 'captions', [])],
        'image_uri': None,
        'mimetype': None,
        'dpi': None,
        'size': None,
    }

    image_ref = getattr(image_item, 'image', None)
    if image_ref is None:
        return metadata

    uri = getattr(image_ref, 'uri', None)
    # Inline base64 data URIs duplicate the PNG saved under extracted/figures
    # and bloat document.json; keep only real (file/http) URIs.
    metadata['image_uri'] = None if str(uri or '').startswith('data:') else uri
    metadata['mimetype'] = getattr(image_ref, 'mimetype', None)
    metadata['dpi'] = getattr(image_ref, 'dpi', None)
    metadata['size'] = getattr(image_ref, 'size', None)
    return metadata



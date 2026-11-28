"""Paths that belong to this checkout.

Parsed papers store absolute paths (``document.json``: ``paths.article_dir``,
``local_path``; vector records: ``pdf_path``, ``article_path``; the
manifest: ``source``, ``output_path``). When the project is copied or moved
(e.g. a second checkout made from the first), those paths still point at the
old location, and following them reads, or worse writes, the other copy.

``inside(path)`` tells whether a path is in this checkout; ``here(path)``
maps a path of another copy of the project to the same file in this one
(matched from ``bib/``, ``output/`` or ``vector_db/`` down), when it exists.
"""

from __future__ import annotations

from pathlib import Path, PureWindowsPath
from typing import Optional

from kb.config import ROOT_DIR

# Top-level folders whose files are matched between copies of the project.
_ANCHORS = ('bib', 'output', 'vector_db')


def inside(path: str | Path, root: Optional[Path] = None) -> bool:
    try:
        Path(path).resolve().relative_to((root or ROOT_DIR).resolve())
        return True
    except (ValueError, OSError):
        return False


def equivalent(path: str | Path, root: Optional[Path] = None) -> Optional[Path]:
    """The same project-relative file in ``root`` (whether it exists or not),
    or None when the path has no ``bib/``, ``output/`` or ``vector_db/`` part."""
    raw = str(path or '')
    if not raw:
        return None
    parts = PureWindowsPath(raw).parts if ('\\' in raw or ':' in raw[:3]) else Path(raw).parts
    for index in range(len(parts) - 1, -1, -1):
        if parts[index] in _ANCHORS:
            return (root or ROOT_DIR).joinpath(*parts[index:])
    return None


def here(path: str | Path, root: Optional[Path] = None) -> str:
    """``path`` if it is in this checkout or cannot be mapped; else the same
    file in this checkout when that exists."""
    raw = str(path or '')
    if not raw or inside(raw, root):
        return raw
    candidate = equivalent(raw, root)
    return str(candidate) if candidate is not None and candidate.exists() else raw

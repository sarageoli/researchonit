"""Atomic file writes that survive Windows file locks.

``os.replace`` fails with PermissionError on Windows while another process
(antivirus, the search indexer, OneDrive sync) briefly holds the target open.
Retrying for a moment is the standard workaround.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

RETRY_DELAYS = (0.02, 0.05, 0.1, 0.2, 0.4, 0.8)


def replace(source: Path | str, target: Path | str) -> None:
    """``os.replace`` with short retries on PermissionError (Windows locks)."""
    for delay in RETRY_DELAYS:
        try:
            os.replace(source, target)
            return
        except PermissionError:
            time.sleep(delay)
    os.replace(source, target)  # last attempt: let the error propagate


def atomic_write_text(path: Path | str, text: str, newline: str | None = None) -> None:
    """Write via a hidden temp file in the same folder, then swap it in."""
    path = Path(path)
    temp = path.with_name(f'.{path.name}.tmp')
    temp.write_text(text, encoding='utf-8', newline=newline)
    try:
        replace(temp, path)
    except OSError:
        temp.unlink(missing_ok=True)
        raise

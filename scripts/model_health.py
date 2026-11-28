"""Models that just failed, so the next call skips them for a while.

A remote model that is overloaded (HTTP 503 "high demand"), times out or is
rate-limited usually stays that way for minutes. Without memory, every
summary, facet extraction and chat answer would wait on it again before
falling back. ``cool(ref)`` marks a model as unavailable for
MODEL_COOLDOWN_SECONDS (or the wait the provider asked for); ``order(refs)``
puts the models that are cooling down last, so they are tried only when
nothing else is left. Shared by the whole process (server or CLI run).
"""

from __future__ import annotations

import os
import threading
import time
from typing import Dict, Iterable, List, Optional, Tuple

MODEL_COOLDOWN_SECONDS = float(os.getenv('MODEL_COOLDOWN_SECONDS', 600))

_lock = threading.Lock()
_until: Dict[str, Tuple[float, str]] = {}  # model ref -> (monotonic deadline, reason)


def _key(ref: str) -> str:
    return (ref or '').strip().lower()


def cool(ref: str, reason: str = '', seconds: Optional[float] = None) -> None:
    """``ref`` ("provider:model") is unavailable for ``seconds``."""
    if not ref:
        return
    with _lock:
        _until[_key(ref)] = (time.monotonic() + (MODEL_COOLDOWN_SECONDS if seconds is None else seconds), reason)


def cooling(ref: str) -> Optional[str]:
    """Why ``ref`` is cooling down, or None when it can be used."""
    with _lock:
        entry = _until.get(_key(ref))
        if entry is None:
            return None
        if entry[0] <= time.monotonic():
            del _until[_key(ref)]
            return None
        return entry[1] or 'recently unavailable'


def order(refs: Iterable[str]) -> List[str]:
    """``refs`` with the ones cooling down moved to the end (order kept otherwise)."""
    refs = list(refs)
    return [r for r in refs if not cooling(r)] + [r for r in refs if cooling(r)]


def reset() -> None:
    with _lock:
        _until.clear()

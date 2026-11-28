"""Machine resources and the slot pools that ingestion stages run in.

Each pipeline stage needs one or more pools:

    download        I/O, a few at once
    parse           Docling: CPU/RAM heavy, sized from cores and free RAM
    write           embedding + Chroma/keyword-index writes, one at a time
    llm:<provider>  model calls: a few for remote APIs, one per local server
    gpu             shared by everything that runs on the local GPU through
                    Ollama (embeddings, local models): one on small GPUs

Sizes come from ``detect()`` and can be overridden in ``.env``
(INGEST_PARSE_WORKERS, INGEST_DOWNLOAD_WORKERS, INGEST_REMOTE_LLM_WORKERS,
INGEST_LOCAL_LLM_WORKERS, INGEST_GPU_WORKERS, INGEST_MAX_ACTIVE_JOBS,
INGEST_MIN_FREE_MB). A pool can be paused, e.g. while a provider's daily
quota is exhausted; heavy stages also wait while free memory is low.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import threading
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from typing import Callable, Dict, Iterator, List, Optional

import psutil

import kb.config  # noqa: F401  (loads .env)


def _env_int(name: str) -> Optional[int]:
    value = os.getenv(name, '').strip()
    return int(value) if value.isdigit() and int(value) > 0 else None


def gpu_memory_gb() -> Optional[float]:
    """Total memory of the first NVIDIA GPU, or None without one."""
    if not shutil.which('nvidia-smi'):
        return None
    try:
        output = subprocess.run(['nvidia-smi', '--query-gpu=memory.total', '--format=csv,noheader,nounits'],
                                capture_output=True, text=True, timeout=5,
                                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0)).stdout
        return round(int(output.strip().splitlines()[0]) / 1024, 1)
    except Exception:
        return None


@dataclass
class Resources:
    cpus: int
    ram_total_gb: float
    ram_available_gb: float
    gpu_gb: Optional[float]
    download: int
    parse: int
    remote_llm: int
    local_llm: int
    gpu: int
    max_active_jobs: int
    min_free_mb: int

    def to_dict(self) -> dict:
        return asdict(self)


def detect() -> Resources:
    """Pool sizes for this machine (``.env`` overrides win). Docling needs
    about 3 GB per parallel parse, so free RAM usually decides."""
    memory = psutil.virtual_memory()
    cpus = os.cpu_count() or 2
    available = memory.available / 2**30
    gpu = gpu_memory_gb()
    parse = _env_int('INGEST_PARSE_WORKERS') or max(1, min(cpus // 4, int(available // 3), 4))
    download = _env_int('INGEST_DOWNLOAD_WORKERS') or 4
    gpu_slots = _env_int('INGEST_GPU_WORKERS') or (2 if gpu and gpu >= 12 else 1)
    return Resources(
        cpus=cpus, ram_total_gb=round(memory.total / 2**30, 1), ram_available_gb=round(available, 1), gpu_gb=gpu,
        download=download, parse=parse,
        remote_llm=_env_int('INGEST_REMOTE_LLM_WORKERS') or 3,
        local_llm=_env_int('INGEST_LOCAL_LLM_WORKERS') or 1,
        gpu=gpu_slots,
        max_active_jobs=_env_int('INGEST_MAX_ACTIVE_JOBS') or (download + parse + 3),
        min_free_mb=_env_int('INGEST_MIN_FREE_MB') or 1500,
    )


class Cancelled(Exception):
    """The job was cancelled while waiting for a slot."""


class Pool:
    def __init__(self, name: str, size: int):
        self.name, self.size = name, max(1, size)
        self.active = 0
        self.waiting = 0
        self.paused_until = 0.0
        self.pause_reason = ''

    @property
    def paused(self) -> bool:
        return time.time() < self.paused_until

    def to_dict(self) -> dict:
        return {'name': self.name, 'size': self.size, 'active': self.active, 'waiting': self.waiting,
                'paused_until': self.paused_until if self.paused else None,
                'pause_reason': self.pause_reason if self.paused else ''}


class ResourceManager:
    """Named pools sharing one condition variable (so waiting jobs notice
    resumes, releases and cancellation)."""

    def __init__(self, resources: Optional[Resources] = None,
                 free_memory_mb: Callable[[], float] = lambda: psutil.virtual_memory().available / 2**20):
        self.resources = resources or detect()
        self.free_memory_mb = free_memory_mb
        self._cond = threading.Condition()
        self.held = ''  # reason while every pool is held (e.g. a backup is copying the stores)
        self._pools: Dict[str, Pool] = {}
        for name, size in (('download', self.resources.download), ('parse', self.resources.parse),
                           ('write', 1), ('gpu', self.resources.gpu)):
            self._pools[name] = Pool(name, size)

    def pool(self, name: str) -> Pool:
        with self._cond:
            if name not in self._pools:
                local = name.split(':', 1)[1] in ('ollama', 'local') if name.startswith('llm:') else False
                size = self.resources.local_llm if local else self.resources.remote_llm
                self._pools[name] = Pool(name, size)
            return self._pools[name]

    def snapshot(self) -> List[dict]:
        with self._cond:
            return [{**pool.to_dict(), 'held': self.held} for pool in self._pools.values()]

    def pause(self, name: str, seconds: float, reason: str) -> None:
        pool = self.pool(name)
        with self._cond:
            pool.paused_until, pool.pause_reason = time.time() + seconds, reason
            self._cond.notify_all()

    def resume(self, name: Optional[str] = None) -> None:
        with self._cond:
            for pool in self._pools.values():
                if name is None or pool.name == name:
                    pool.paused_until = 0.0
            self._cond.notify_all()

    def hold(self, reason: str) -> None:
        """Stop handing out slots (running stages finish) until ``release``."""
        with self._cond:
            self.held = reason
            self._cond.notify_all()

    def release(self) -> None:
        with self._cond:
            self.held = ''
            self._cond.notify_all()

    def wait_idle(self, timeout: float) -> bool:
        """Wait until no stage holds a slot; False on timeout."""
        deadline = time.monotonic() + timeout
        with self._cond:
            while any(pool.active for pool in self._pools.values()):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._cond.wait(timeout=min(1.0, remaining))
        return True

    def wake(self) -> None:
        with self._cond:
            self._cond.notify_all()

    @contextmanager
    def acquire(self, names: List[str], cancelled: Callable[[], bool] = lambda: False,
                on_wait: Callable[[str], None] = lambda reason: None, heavy: bool = False) -> Iterator[None]:
        """Hold one slot of every pool in ``names`` (taken together, so two
        jobs never deadlock holding one pool each). ``heavy`` stages also wait
        for INGEST_MIN_FREE_MB of free memory. Raises Cancelled."""
        pools = [self.pool(n) for n in sorted(set(names))]
        with self._cond:
            for pool in pools:
                pool.waiting += 1
            try:
                while True:
                    if cancelled():
                        raise Cancelled()
                    paused = next((p for p in pools if p.paused), None)
                    full = next((p for p in pools if p.active >= p.size), None)
                    low_memory = heavy and self.free_memory_mb() < self.resources.min_free_mb
                    if self.held:
                        on_wait(self.held)
                    elif paused:
                        on_wait(paused.pause_reason or f'{paused.name} paused')
                    elif full:
                        on_wait(f'waiting for a free {full.name} slot ({full.active}/{full.size} busy)')
                    elif low_memory:
                        on_wait(f'waiting for memory (less than {self.resources.min_free_mb} MB free)')
                    else:
                        break
                    self._cond.wait(timeout=1.0)
                for pool in pools:
                    pool.active += 1
            finally:
                for pool in pools:
                    pool.waiting -= 1
        try:
            yield
        finally:
            with self._cond:
                for pool in pools:
                    pool.active -= 1
                self._cond.notify_all()

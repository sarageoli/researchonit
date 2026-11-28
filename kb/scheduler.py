"""Ingestion job scheduler: many papers at once, within the machine's means.

A job is one paper going through its stages in order (download → parse →
embed → summarize → facets, see kb/stages.py). Jobs run in parallel, but
every stage first takes a slot in the resource pools it needs
(kb/resources.py): at most N Docling parses at a time (sized from cores and
free RAM), one writer for embeddings, a few calls per remote LLM provider,
one at a time on the local GPU. A stage that is waiting shows why.

- Runs in the web server's process (no subprocess per paper): Docling is
  loaded once, and Chroma has a single writer process.
- Jobs are saved in the catalog; after a restart, unfinished jobs resume
  from their first unfinished stage.
- A daily quota pauses that provider's pool for QUOTA_PAUSE_MINUTES (or until
  ``resume_pools``) instead of failing the job; other stages keep running.
- Batch-level work (inventory mention scan, fresh retrievers, freeing the
  Docling converters) runs once when the queue drains, not after every paper.
- Cancelling takes effect at the next stage boundary or while waiting; a
  stage that is already running (e.g. a Docling parse) finishes first.
"""

from __future__ import annotations

import collections
import logging
import os
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Deque, Dict, List, Optional

from kb.resources import Cancelled, ResourceManager
from scripts.ingest_jobs import IngestError, IngestOptions, safe_filename, store_pdf, DEFAULT_SOURCE_DIR

logger = logging.getLogger('kb.scheduler')

ACTIVE = ('queued', 'waiting', 'running')
FINISHED = ('done', 'error', 'cancelled')
QUOTA_PAUSE_SECONDS = float(os.getenv('QUOTA_PAUSE_MINUTES', 60)) * 60
SCAN_EVERY = 20  # also run the batch work after this many papers changed their inventory


@dataclass
class Job:
    id: str
    origin: str                 # 'url' | 'upload' | 'paper' (redo stages of a paper in the library)
    source: str                 # the URL, the uploaded file name or the doc_id
    options: IngestOptions
    status: str = 'queued'      # queued | waiting | running | done | error | cancelled
    stage: str = ''
    stages: List[str] = field(default_factory=list)
    done_stages: List[str] = field(default_factory=list)
    name: str = ''              # PDF stem in bib/articles
    doc_id: str = ''
    pdf_path: str = ''
    json_path: str = ''
    duplicate: bool = False
    error: str = ''
    waiting: str = ''           # why a job is waiting (busy pool, quota, memory)
    warnings: List[str] = field(default_factory=list)
    progress: Dict[str, Any] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    started_at: Optional[float] = None
    finished_at: Optional[float] = None
    log: Deque[str] = field(default_factory=lambda: collections.deque(maxlen=400))
    name_hint: str = ''
    source_dir: str = ''
    cancel_requested: bool = False

    def set_pdf(self, path: Path, duplicate: bool) -> None:
        self.name, self.pdf_path, self.duplicate = path.stem, str(path), duplicate
        self.doc_id = safe_filename(path.stem)

    def to_dict(self, with_log: bool = False) -> dict:
        data = {k: v for k, v in asdict(self).items()
                if k not in ('log', 'options', 'name_hint', 'source_dir', 'cancel_requested')}
        data['options'] = asdict(self.options)
        if with_log:
            data['log'] = list(self.log)
        else:
            data['last_line'] = self.log[-1] if self.log else ''
        return data

    @classmethod
    def from_dict(cls, data: dict) -> 'Job':
        fields = {k: v for k, v in data.items() if k in cls.__dataclass_fields__ and k not in ('log', 'options')}
        job = cls(options=IngestOptions(**{k: v for k, v in (data.get('options') or {}).items()
                                           if k in IngestOptions.__dataclass_fields__}), **fields)
        job.log.extend(data.get('log') or [])
        return job


class _JobLogHandler(logging.Handler):
    """Pipeline log events of the thread's current job go into its log."""

    def __init__(self, scheduler: 'Scheduler'):
        super().__init__(level=logging.INFO)
        self.scheduler = scheduler

    def emit(self, record: logging.LogRecord) -> None:
        job = getattr(self.scheduler._local, 'job', None)
        if job is not None:
            self.scheduler._log(job, record.getMessage()[:500], persist=False)


class Scheduler:
    def __init__(self, stages: Optional[Dict[str, Any]] = None, resources: Optional[ResourceManager] = None,
                 persist: bool = True, keep: int = 200, quota_pause: float = QUOTA_PAUSE_SECONDS,
                 on_job_finished: Optional[Callable[[Job], None]] = None,
                 on_batch_finished: Optional[Callable[[List[str], Callable[[str], None]], None]] = None,
                 source_dir: Path = DEFAULT_SOURCE_DIR):
        if stages is None:
            from kb.stages import STAGES, finish_batch

            stages, on_batch_finished = STAGES, on_batch_finished or finish_batch
        self.stages = stages
        self.resources = resources or ResourceManager()
        self.persist, self.keep, self.quota_pause = persist, keep, quota_pause
        self.on_job_finished, self.on_batch_finished = on_job_finished, on_batch_finished
        self.source_dir = Path(source_dir)
        self.version = 0  # bumped on every change (the SSE stream watches it)
        self._jobs: 'collections.OrderedDict[str, Job]' = collections.OrderedDict()
        self._pending: Deque[str] = collections.deque()
        self._running: set = set()
        self._changed_facets: List[str] = []
        self._lock = threading.RLock()
        self._wake = threading.Condition(self._lock)
        self._local = threading.local()
        self._dispatcher: Optional[threading.Thread] = None
        self._stopping = False
        self._log_handler = _JobLogHandler(self)

    # -- lifecycle -------------------------------------------------------

    def start(self, recover: bool = True) -> 'Scheduler':
        with self._lock:
            if self._dispatcher is not None and self._dispatcher.is_alive():
                return self
            self._stopping = False
            if recover and self.persist:
                self._recover()
            from scripts.pipeline_log import LOGGER_NAME

            pipeline_logger = logging.getLogger(LOGGER_NAME)
            if self._log_handler not in pipeline_logger.handlers:
                pipeline_logger.addHandler(self._log_handler)
            self._dispatcher = threading.Thread(target=self._dispatch, name='kb-scheduler', daemon=True)
            self._dispatcher.start()
        return self

    def stop(self) -> None:
        with self._lock:
            self._stopping = True
            self._wake.notify_all()
        self.resources.wake()

    def _recover(self) -> None:
        """Unfinished jobs of a previous run go back to the queue."""
        try:
            from kb.catalog import get_catalog

            rows = get_catalog().load_jobs(self.keep)
        except Exception as exc:
            logger.warning('Could not load saved jobs: %s', exc)
            return
        for data in rows:
            job = Job.from_dict(data)
            job.source_dir = str(self.source_dir)
            if job.status in ACTIVE:
                job.status, job.stage, job.waiting = 'queued', '', ''
                job.log.append('Resumed after a restart.')
                self._pending.append(job.id)
            self._jobs[job.id] = job
            self._save(job)

    # -- submitting ------------------------------------------------------

    def _new(self, origin: str, source: str, options: IngestOptions, **fields) -> Job:
        job = Job(uuid.uuid4().hex[:12], origin, source, options, stages=options.stages(origin),
                  source_dir=str(self.source_dir), **fields)
        if not job.stages:
            raise IngestError('Nothing to do: choose at least one stage.')
        return job

    def submit_url(self, url: str, options: IngestOptions, name: str = '') -> Job:
        return self.submit(self._new('url', url, options, name_hint=name))

    def submit_upload(self, data: bytes, filename: str, options: IngestOptions) -> Job:
        """Saved into bib/articles right away (raises IngestError if not a PDF)."""
        path, duplicate = store_pdf(data, Path(filename).stem, self.source_dir)
        job = self._new('upload', filename, options)
        job.set_pdf(path, duplicate)
        return self.submit(job)

    def submit_file(self, path: Path, options: IngestOptions) -> Job:
        """A PDF already on disk (library folder or shared bibliography),
        processed where it is: no copy is made."""
        job = self._new('upload', path.name, options)
        job.set_pdf(path, False)
        return self.submit(job)

    def submit_paper(self, doc_id: str, options: IngestOptions, pdf_path: str = '') -> Job:
        job = self._new('paper', doc_id, options, doc_id=doc_id, name=doc_id, pdf_path=pdf_path)
        return self.submit(job)

    def submit(self, job: Job) -> Job:
        with self._wake:
            self._jobs[job.id] = job
            self._pending.append(job.id)
            finished = [j for j in self._jobs.values() if j.status in FINISHED]
            for old in finished[:max(0, len(self._jobs) - self.keep)]:
                self._jobs.pop(old.id, None)
            self._touch(job)
            self._wake.notify_all()
        return job

    # -- reading ---------------------------------------------------------

    def list(self, status: Optional[str] = None, limit: Optional[int] = None) -> List[dict]:
        with self._lock:
            jobs = [j for j in reversed(self._jobs.values()) if not status or j.status == status]
            return [j.to_dict() for j in jobs[:limit]]

    def history(self, group: str = 'all', query: str = '', status: str = '', offset: int = 0,
                limit: int = 50) -> dict:
        """A page of jobs for the Jobs page, newest first. Finished jobs come
        from the catalog (the whole history, not only the ones in memory);
        jobs still in memory are returned with their live state."""
        groups = {'active': list(ACTIVE), 'finished': list(FINISHED), 'all': [*ACTIVE, *FINISHED]}
        statuses = [status] if status else groups.get(group, groups['all'])
        offset, limit = max(0, offset), max(1, min(limit, 200))
        query = (query or '').strip().lower()
        if self.persist and group != 'active':
            from kb.catalog import get_catalog

            catalog = get_catalog()
            rows, total = catalog.query_jobs(statuses, query, offset, limit)
            counts = catalog.job_counts()
            with self._lock:
                rows = [self._jobs[r['id']].to_dict() if r.get('id') in self._jobs else r for r in rows]
        else:
            with self._lock:
                matching = [j for j in reversed(self._jobs.values()) if j.status in statuses and (
                    not query or query in f'{j.name} {j.source} {j.doc_id}'.lower())]
                rows = [j.to_dict() for j in matching[offset:offset + limit]]
                total = len(matching)
            counts = self.counts()
        counts = {**counts, **{s: n for s, n in self.counts().items() if s in ACTIVE}}
        return {'jobs': rows, 'total': total, 'offset': offset, 'limit': limit,
                'groups': {name: sum(counts.get(s, 0) for s in members) for name, members in groups.items()}}

    def get(self, job_id: str) -> Optional[dict]:
        with self._lock:
            job = self._jobs.get(job_id)
            return job.to_dict(with_log=True) if job else None

    def counts(self) -> Dict[str, int]:
        with self._lock:
            return dict(collections.Counter(j.status for j in self._jobs.values()))

    def snapshot(self) -> dict:
        return {'version': self.version, 'counts': self.counts(), 'pools': self.resources.snapshot(),
                'resources': self.resources.resources.to_dict()}

    # -- control ---------------------------------------------------------

    def cancel(self, job_id: str) -> bool:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job.status not in ACTIVE:
                return False
            job.cancel_requested = True
            if job.id in self._pending:
                self._pending.remove(job.id)
                self._finish(job, 'cancelled')
            else:
                self._log(job, 'Cancelling: the current stage finishes first.')
        self.resources.wake()
        return True

    def retry(self, job_id: str) -> Optional[Job]:
        """Queue a failed or cancelled job again from its first unfinished stage."""
        with self._wake:
            job = self._jobs.get(job_id)
            if job is None or job.status not in ('error', 'cancelled'):
                return None
            job.status, job.error, job.waiting, job.cancel_requested = 'queued', '', '', False
            job.finished_at = None
            self._log(job, 'Retrying.')
            self._pending.append(job.id)
            self._wake.notify_all()
        return job

    def resume_pools(self, name: Optional[str] = None) -> None:
        """Lift quota pauses now (e.g. after adding credits)."""
        self.resources.resume(name)

    # -- running ---------------------------------------------------------

    def _dispatch(self) -> None:
        while True:
            with self._wake:
                while not self._stopping and (not self._pending or
                                              len(self._running) >= self.resources.resources.max_active_jobs):
                    self._wake.wait(timeout=5)
                if self._stopping:
                    return
                job = self._jobs.get(self._pending.popleft())
                if job is None or job.status != 'queued':
                    continue
                self._running.add(job.id)
            threading.Thread(target=self._run, args=(job,), name=f'job-{job.id}', daemon=True).start()

    def _run(self, job: Job) -> None:
        self._local.job = job
        try:
            with self._lock:
                job.started_at = job.started_at or time.time()
                self._set(job, status='running')
            for name in job.stages:
                if name in job.done_stages:
                    continue
                if job.cancel_requested:
                    raise Cancelled()
                self._run_stage(job, name)
                with self._lock:
                    job.done_stages.append(name)
                    self._set(job, stage='', waiting='')
            self._finish(job, 'done')
        except Cancelled:
            self._finish(job, 'cancelled')
        except Exception as exc:
            logger.warning('Job %s (%s) failed: %s', job.id, job.name or job.source, exc, exc_info=True)
            job.error = str(exc) if isinstance(exc, (IngestError, RuntimeError, ValueError)) else \
                f'{type(exc).__name__}: {exc}'
            self._log(job, f'Error: {job.error}')
            self._finish(job, 'error')
        finally:
            self._local.job = None
            self._after(job)

    def _run_stage(self, job: Job, name: str) -> None:
        from kb.stages import StageContext, quota_pool
        from scripts.summarization import DailyQuotaExceeded

        stage = self.stages[name]

        def on_wait(reason: str) -> None:
            if job.waiting != reason:
                with self._lock:
                    self._set(job, status='waiting', stage=name, waiting=reason)

        while True:
            with self.resources.acquire(stage.pools(job), cancelled=lambda: job.cancel_requested,
                                        on_wait=on_wait, heavy=stage.heavy):
                with self._lock:
                    self._set(job, status='running', stage=name, waiting='')
                started = time.monotonic()
                try:
                    stage.run(job, StageContext(log=lambda message: self._log(job, message)))
                except DailyQuotaExceeded as exc:
                    pool = quota_pool(name, job)
                    if pool is None:
                        raise
                    until = datetime.fromtimestamp(time.time() + self.quota_pause).strftime('%H:%M')
                    reason = f'{pool[4:]} daily quota exhausted; retrying at {until} (or resume now)'
                    self._log(job, f'{exc}'[:300])
                    self.resources.pause(pool, self.quota_pause, reason)
                    continue  # waits in acquire() until the pause ends
                self._log(job, f'{name} finished in {time.monotonic() - started:.0f}s')
                return

    def _after(self, job: Job) -> None:
        batch: Optional[List[str]] = None
        with self._wake:
            self._running.discard(job.id)
            if job.progress.get('facets_changed') and job.json_path:
                job.progress['facets_changed'] = False
                self._changed_facets.append(job.json_path)
            drained = not self._pending and not self._running
            if self._changed_facets and (drained or len(self._changed_facets) >= SCAN_EVERY) or \
                    (drained and job.status == 'done'):
                batch, self._changed_facets = self._changed_facets, []
            self._wake.notify_all()
        if self.on_job_finished:
            try:
                self.on_job_finished(job)
            except Exception as exc:
                logger.warning('on_job_finished failed: %s', exc)
        if batch is not None and self.on_batch_finished:
            try:
                self.on_batch_finished(batch, lambda message: logger.info(message))
            except Exception as exc:
                logger.warning('Batch work after the queue drained failed: %s', exc)

    # -- state helpers ---------------------------------------------------

    def _finish(self, job: Job, status: str) -> None:
        with self._lock:
            job.finished_at = time.time()
            if status == 'cancelled':
                job.log.append('Cancelled.')
            self._set(job, status=status, stage='' if status == 'done' else job.stage, waiting='')

    def _set(self, job: Job, **changes) -> None:
        for key, value in changes.items():
            setattr(job, key, value)
        self._touch(job)

    def _touch(self, job: Job, persist: bool = True) -> None:
        job.updated_at = time.time()
        self.version += 1
        if persist:
            self._save(job)

    def _log(self, job: Job, message: str, persist: bool = True) -> None:
        with self._lock:
            job.log.append(message)
            self._touch(job, persist=persist)

    def _save(self, job: Job) -> None:
        if not self.persist:
            return
        try:
            from kb.catalog import get_catalog

            get_catalog().save_job(job.to_dict(with_log=True))
        except Exception as exc:  # the job keeps running; only its record is stale
            logger.warning('Could not save job %s: %s', job.id, exc)

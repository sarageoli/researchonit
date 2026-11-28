"""Job scheduler with fake stages: parallelism within pool limits, resume
after a restart, quota pauses, cancellation, batch work and the jobs API."""

import threading
import time

import pytest

from kb.resources import ResourceManager, Resources
from kb.scheduler import Scheduler
from kb.stages import Stage
from scripts.ingest_jobs import IngestOptions
from scripts.summarization import DailyQuotaExceeded

PDF = b'%PDF-1.7\nfake paper\n%%EOF'


def resources(parse=2, max_active=8, min_free_mb=0, free_mb=10_000):
    spec = Resources(cpus=8, ram_total_gb=16, ram_available_gb=8, gpu_gb=None, download=2, parse=parse,
                     remote_llm=2, local_llm=1, gpu=1, max_active_jobs=max_active, min_free_mb=min_free_mb)
    return ResourceManager(spec, free_memory_mb=lambda: free_mb)


class Tracker:
    """Records how many fake stages of each name run at the same time."""

    def __init__(self):
        self.lock = threading.Lock()
        self.now, self.peak, self.calls = {}, {}, []

    def stage(self, name, pools, seconds=0.05, heavy=False, fail=None):
        def run(job, ctx):
            with self.lock:
                self.now[name] = self.now.get(name, 0) + 1
                self.peak[name] = max(self.peak.get(name, 0), self.now[name])
                self.calls.append((job.id, name))
            try:
                time.sleep(seconds)
                if fail:
                    fail(job)
                ctx.log(f'{name} ok')
            finally:
                with self.lock:
                    self.now[name] -= 1
        return Stage(name, run, lambda job: list(pools), heavy=heavy)


def wait_for(scheduler, ids, timeout=10):
    deadline = time.time() + timeout
    while time.time() < deadline:
        jobs = [scheduler.get(i) for i in ids]
        if all(j['status'] in ('done', 'error', 'cancelled') for j in jobs):
            return jobs
        time.sleep(0.02)
    raise AssertionError([(j['id'], j['status'], j['waiting']) for j in jobs])


def make(tmp_path, stages, **kwargs):
    kwargs.setdefault('resources', resources())
    return Scheduler(stages=stages, persist=kwargs.pop('persist', False), source_dir=tmp_path / 'articles',
                     **kwargs)


def upload(scheduler, n, options=None):
    return [scheduler.submit_upload(PDF + bytes([i]), f'paper{i}.pdf', options or IngestOptions(facets=False))
            for i in range(n)]


def test_parallel_jobs_respect_pool_sizes(tmp_path):
    tracker = Tracker()
    stages = {'parse': tracker.stage('parse', ['parse'], 0.1), 'embed': tracker.stage('embed', ['write'], 0.05)}
    scheduler = make(tmp_path, stages).start()
    jobs = upload(scheduler, 6)
    results = wait_for(scheduler, [j.id for j in jobs])
    assert all(r['status'] == 'done' and r['done_stages'] == ['parse', 'embed'] for r in results)
    assert tracker.peak == {'parse': 2, 'embed': 1}  # parallel, but never above the pool sizes


def test_waiting_jobs_say_why(tmp_path):
    gate = threading.Event()
    stages = {'parse': Stage('parse', lambda job, ctx: gate.wait(5), lambda job: ['parse']),
              'embed': Stage('embed', lambda job, ctx: None, lambda job: ['write'])}
    scheduler = make(tmp_path, stages, resources=resources(parse=1)).start()
    first, second = upload(scheduler, 2)
    deadline = time.time() + 5
    while scheduler.get(second.id)['status'] != 'waiting' and time.time() < deadline:
        time.sleep(0.02)
    assert 'parse slot' in scheduler.get(second.id)['waiting']
    assert any(p['name'] == 'parse' and p['active'] == 1 and p['waiting'] == 1 for p in scheduler.snapshot()['pools'])
    gate.set()
    assert [r['status'] for r in wait_for(scheduler, [first.id, second.id])] == ['done', 'done']


def test_heavy_stages_wait_for_memory(tmp_path):
    free = {'mb': 100}
    spec = resources(min_free_mb=500).resources
    manager = ResourceManager(spec, free_memory_mb=lambda: free['mb'])
    stages = {'parse': Stage('parse', lambda job, ctx: None, lambda job: ['parse'], heavy=True),
              'embed': Stage('embed', lambda job, ctx: None, lambda job: ['write'])}
    scheduler = make(tmp_path, stages, resources=manager).start()
    (job,) = upload(scheduler, 1)
    time.sleep(0.3)
    assert scheduler.get(job.id)['status'] == 'waiting' and 'memory' in scheduler.get(job.id)['waiting']
    free['mb'] = 5000
    assert wait_for(scheduler, [job.id])[0]['status'] == 'done'


def test_failure_stops_the_job_and_retry_resumes_from_the_failed_stage(tmp_path):
    tracker = Tracker()
    attempts = {'n': 0}

    def flaky(job):
        attempts['n'] += 1
        if attempts['n'] == 1:
            raise ValueError('model unavailable')

    stages = {'parse': tracker.stage('parse', ['parse']), 'embed': tracker.stage('embed', ['write'], fail=flaky)}
    scheduler = make(tmp_path, stages).start()
    (job,) = upload(scheduler, 1)
    failed = wait_for(scheduler, [job.id])[0]
    assert failed['status'] == 'error' and failed['error'] == 'model unavailable' and failed['stage'] == 'embed'
    scheduler.retry(job.id)
    done = wait_for(scheduler, [job.id])[0]
    assert done['status'] == 'done' and [c[1] for c in tracker.calls].count('parse') == 1


def test_daily_quota_pauses_the_provider_pool_then_resumes(tmp_path):
    calls = {'n': 0}

    def summarize(job, ctx):
        calls['n'] += 1
        if calls['n'] == 1:
            raise DailyQuotaExceeded('gemini:x daily quota exhausted')

    stages = {'parse': Stage('parse', lambda job, ctx: None, lambda job: ['parse']),
              'embed': Stage('embed', lambda job, ctx: None, lambda job: ['write']),
              'summarize': Stage('summarize', summarize, lambda job: ['llm:gemini'])}
    scheduler = make(tmp_path, stages, quota_pause=60).start()
    (job,) = upload(scheduler, 1, IngestOptions(facets=False, summary_kinds=['brief'], summary_model='gemini:x'))
    deadline = time.time() + 5
    while 'quota' not in scheduler.get(job.id)['waiting'] and time.time() < deadline:
        time.sleep(0.02)
    assert scheduler.get(job.id)['status'] == 'waiting'
    paused = next(p for p in scheduler.snapshot()['pools'] if p['name'] == 'llm:gemini')
    assert paused['paused_until'] and 'quota' in paused['pause_reason']
    scheduler.resume_pools()
    assert wait_for(scheduler, [job.id])[0]['status'] == 'done' and calls['n'] == 2


def test_cancel_queued_and_waiting_jobs(tmp_path):
    gate = threading.Event()
    stages = {'parse': Stage('parse', lambda job, ctx: gate.wait(5), lambda job: ['parse']),
              'embed': Stage('embed', lambda job, ctx: None, lambda job: ['write'])}
    scheduler = make(tmp_path, stages, resources=resources(parse=1, max_active=2)).start()
    running, waiting, queued = upload(scheduler, 3)
    deadline = time.time() + 5
    while scheduler.get(waiting.id)['status'] != 'waiting' and time.time() < deadline:
        time.sleep(0.02)
    assert scheduler.get(queued.id)['status'] == 'queued'  # max_active=2
    assert scheduler.cancel(queued.id) and scheduler.get(queued.id)['status'] == 'cancelled'
    assert scheduler.cancel(waiting.id)
    gate.set()
    results = wait_for(scheduler, [running.id, waiting.id, queued.id])
    assert [r['status'] for r in results] == ['done', 'cancelled', 'cancelled']
    assert not scheduler.cancel(running.id)  # already finished


def test_batch_work_runs_once_when_the_queue_drains(tmp_path):
    batches = []

    def facets(job, ctx):
        job.json_path = f'/out/{job.name}/processed/document.json'
        job.progress['facets_changed'] = True

    stages = {'parse': Stage('parse', lambda job, ctx: time.sleep(0.05), lambda job: ['parse']),
              'embed': Stage('embed', lambda job, ctx: None, lambda job: ['write']),
              'facets': Stage('facets', facets, lambda job: ['llm:gemini'])}
    scheduler = make(tmp_path, stages, on_batch_finished=lambda changed, log: batches.append(sorted(changed))).start()
    jobs = upload(scheduler, 3, IngestOptions())
    wait_for(scheduler, [j.id for j in jobs])
    deadline = time.time() + 2
    while not batches and time.time() < deadline:
        time.sleep(0.02)
    assert batches == [sorted(f'/out/paper{i}/processed/document.json' for i in range(3))]


def test_unfinished_jobs_resume_after_a_restart(tmp_path):
    tracker = Tracker()
    stages = {'parse': tracker.stage('parse', ['parse']), 'embed': tracker.stage('embed', ['write'])}
    before = make(tmp_path, stages, persist=True)  # never started: the server "stopped"
    (job,) = upload(before, 1)
    with before._lock:  # it had finished parsing when it stopped
        job.done_stages.append('parse')
        job.status = 'running'
        before._save(job)

    after = make(tmp_path, stages, persist=True).start()
    resumed = wait_for(after, [job.id])[0]
    assert resumed['status'] == 'done' and 'Resumed after a restart.' in resumed['log']
    assert [c[1] for c in tracker.calls] == ['embed']  # parse was not redone


@pytest.fixture
def client(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from kb.api import services
    from kb.api.app import create_app

    scheduler = make(tmp_path, {})  # never started: jobs stay queued
    monkeypatch.setattr(services, 'scheduler', scheduler)

    class Retriever:
        @staticmethod
        def paper_meta(doc_id):
            return {'pdf_path': f'/bib/{doc_id}.pdf'} if doc_id in ('camel', 'A-mem') else {}

    monkeypatch.setattr(services, 'retriever_for', lambda *a, **k: Retriever())
    return TestClient(create_app())


def test_jobs_api_queues_actions_on_papers(client):
    assert client.post('/api/jobs', json={'doc_ids': [], 'options': {'actions': ['facets']}}).status_code == 400
    assert client.post('/api/jobs', json={'doc_ids': ['camel'], 'options': {}}).status_code == 400
    assert client.post('/api/jobs', json={'doc_ids': ['camel'], 'options': {'actions': ['delete']}}).status_code == 400
    assert client.post('/api/jobs', json={'doc_ids': ['nope'], 'options': {'actions': ['facets']}}).status_code == 404

    response = client.post('/api/jobs', json={'doc_ids': ['camel', 'A-mem'],
                                              'options': {'actions': ['summarize'], 'summary_kinds': ['brief']}})
    assert response.status_code == 202
    jobs = response.json()['jobs']
    assert [j['stages'] for j in jobs] == [['summarize'], ['summarize']]
    assert jobs[0]['origin'] == 'paper' and jobs[0]['doc_id'] == 'camel' and jobs[0]['options']['force_summary']

    listing = client.get('/api/jobs').json()
    assert listing['counts'] == {'queued': 2} and {p['name'] for p in listing['pools']} >= {'parse', 'write'}
    assert listing['resources']['parse'] == 2
    assert client.delete(f"/api/jobs/{jobs[0]['id']}").json() == {'status': 'success'}
    assert client.post(f"/api/jobs/{jobs[0]['id']}/retry").json()['job']['status'] == 'queued'
    assert client.get('/api/jobs/unknown').status_code == 404
    assert client.post('/api/jobs/resume').status_code == 200


def test_job_events_stream_sends_the_job_list(client):
    import asyncio
    import json

    from kb.api.routers.jobs import event_stream

    client.post('/api/jobs', json={'doc_ids': ['camel'], 'options': {'actions': ['facets']}})

    class Request:  # the browser leaves after the first event
        calls = 0

        async def is_disconnected(self):
            self.calls += 1
            return self.calls > 1

    async def collect():
        return [chunk async for chunk in event_stream(Request(), interval=0)]

    (chunk,) = asyncio.run(collect())
    head, data = chunk.strip().split('\n')
    payload = json.loads(data[len('data: '):])
    assert head == 'event: jobs' and payload['counts'] == {'queued': 1} and payload['jobs'][0]['doc_id'] == 'camel'

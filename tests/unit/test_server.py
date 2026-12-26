"""The HTTP API over a job queue and store, without a node: the test plays the node."""

from __future__ import annotations

import io
import re
import time
import weakref
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image as PILImage
from starlette.applications import Starlette
from starlette.testclient import TestClient
from starlette.types import ASGIApp

from schedocr.core.events import Ev, Event
from schedocr.core.ids import JobId, PageId
from schedocr.core.jobs import Job, Page, Slo
from schedocr.core.units import NS_PER_S
from schedocr.pages import PageRef, view
from schedocr.server.app import make_app
from schedocr.server.assets import load_assets
from schedocr.server.intake import Intake
from schedocr.server.jobs import JobStore, QueuedJobs
from schedocr.server.spool import Spool
from schedocr.workflow.base import Block, PageDocument, PageOutputs


def png(width: int = 30, height: int = 20) -> bytes:
    buf = io.BytesIO()
    PILImage.fromarray(np.full((height, width, 3), 255, np.uint8)).save(buf, format="PNG")
    return buf.getvalue()


async def draw(ref: PageRef, max_px: int) -> bytes:
    return view(ref, max_px)


class Server:
    def __init__(self, tmp_path: Path, keep_bytes: int = 1 << 20, keep_ended: int = 100) -> None:
        self.now = 7 * NS_PER_S
        self.queue = QueuedJobs()
        self.refs: dict[PageId, PageRef] = {}
        self.spool = Spool(tmp_path / "spool", self.refs, keep_bytes)
        self.store = JobStore(keep_ended, on_drop=self.spool.drop)
        self.intake = Intake(self.spool, self.queue, self.store, Slo())
        self.http = TestClient(self.app())

    def app(self, **options: Any) -> ASGIApp:
        return make_app(
            self.intake, self.store, self.spool, draw, lambda: self.now, lambda: True, {"gpu": "x"},
            **options,
        )  # fmt: skip

    def post(self, *names: str, job: str | None = None) -> object:
        files = [("file", (n, png(), "image/png")) for n in names]
        return self.http.post("/jobs", params={} if job is None else {"id": job}, files=files)

    def event(self, ev: Ev, **fields: object) -> None:
        for sink in (self.spool, self.store):  # the order of server/run.py
            sink.on_event(Event(ev, self.now, fields))

    def done(self, job: str, *docs: PageDocument) -> None:
        """The job runs and is done, with a document per page."""
        self.event(Ev.JOB_ARRIVED, job=job)
        for i, doc in enumerate(docs):
            page = Page(PageId(f"{job}-p{i}"), JobId(job), i, 30, 20)
            for sink in (self.spool, self.store):
                sink.on_page(PageOutputs(page, {}, {}), doc)
        self.event(Ev.JOB_DONE, job=job, latency_ns=1, on_time=True)


def test_a_job_is_stamped_on_receipt_and_queued(tmp_path: Path) -> None:
    s = Server(tmp_path)
    r = s.post("a.png", "b.png", job="j1")
    assert r.status_code == 202  # type: ignore[attr-defined]
    # deadline = arrival + 10 s + 5 s per page
    assert r.json() == {"job": "j1", "pages": 2, "deadline_in_s": 10 + 2 * 5}  # type: ignore[attr-defined]
    [job] = s.queue.poll(0)
    assert job.arrival_ns == 7 * NS_PER_S and [p.width for p in job.pages] == [30, 30]
    assert s.refs[PageId("j1-p1")].path.name == "b.png"
    assert s.http.get("/jobs/j1").json()["state"] == "queued"


def test_bad_requests_are_refused(tmp_path: Path) -> None:
    s = Server(tmp_path)
    assert s.post("a.png", job="j1").status_code == 202  # type: ignore[attr-defined]
    assert s.post("a.png", job="j1").status_code == 409  # type: ignore[attr-defined]
    (tmp_path / "keep.txt").write_text("x")
    for bad in ("../x", "..", ".", ".hidden", "-x", "a/b", "x" * 65):
        assert s.post("a.png", job=bad).status_code == 400, bad  # type: ignore[attr-defined]
    assert s.post("a.txt").status_code == 415  # type: ignore[attr-defined]
    assert s.http.post("/jobs").status_code == 400
    assert s.http.get("/jobs/nope").status_code == 404
    r = s.http.post("/jobs", files=[("file", ("bad.png", b"not a PNG", "image/png"))])
    assert r.status_code == 400 and "bad.png: unreadable" in r.json()["error"]
    assert str(tmp_path) not in r.json()["error"]  # where the server keeps files is its own affair
    assert len(s.queue.poll(0)) == 1
    # a refused job leaves nothing in the spool, and nothing outside it is touched
    assert len(list((tmp_path / "spool").iterdir())) == 1
    assert (tmp_path / "keep.txt").exists()


def test_a_job_follows_the_node_events_and_its_files_go_when_it_is_forgotten(
    tmp_path: Path,
) -> None:
    s = Server(tmp_path)
    s.post("a.png", job="j1")
    [job] = s.queue.poll(0)
    s.event(Ev.JOB_ARRIVED, job="j1", pages=1, deadline_ns=job.deadline_ns)
    assert s.http.get("/jobs/j1/result").status_code == 409
    doc = PageDocument("# a", ())
    s.store.on_page(PageOutputs(job.pages[0], {}, {}), doc)
    s.event(Ev.PAGE_DONE, job="j1", page="j1-p0", latency_ns=1)
    s.event(Ev.JOB_DONE, job="j1", latency_ns=3 * NS_PER_S, on_time=True)
    status = s.http.get("/jobs/j1").json()
    assert status["state"] == "done" and status["on_time"] and status["latency_s"] == 3
    result = s.http.get("/jobs/j1/result").json()
    assert result["pages"] == [
        {"index": 0, "width": 30, "height": 20, "markdown": "# a", "blocks": []}
    ]
    assert not s.refs  # the node is done with its pages
    assert len(list((tmp_path / "spool").iterdir())) == 1  # they can still be looked at
    assert s.http.get("/jobs").json() == {"queued": 0, "running": 0, "done": 1, "failed": 0}
    assert s.http.delete("/jobs/j1").status_code == 204
    assert s.http.get("/jobs/j1").status_code == 404
    assert not list((tmp_path / "spool").iterdir())


def test_the_queue_finishes_once_closed_and_drained(tmp_path: Path) -> None:
    s = Server(tmp_path)
    s.post("a.png")
    s.queue.close()
    assert not s.queue.finished
    assert [j.job_id for j in s.queue.poll(0)] == ["job-1"]
    assert s.queue.finished


def test_prometheus_counts_what_the_events_say() -> None:
    from schedocr.server.metrics import PrometheusSink

    fresh = PrometheusSink(
        workers=1, budget_bytes=1, device_index=99, models=["layout/m"], worker_ids=["w0"],
        run={"run": "P_4g_r1", "workers": "1"},
    )  # fmt: skip
    text = fresh.scrape()[0].decode()
    for line in [  # there before anything happened
        'schedocr_run_info{run="P_4g_r1",workers="1"} 1.0',
        'schedocr_jobs_finished_total{outcome="done"} 0.0',
        'schedocr_ooms_total{model="layout/m",stage="run"} 0.0',
        'schedocr_ooms_total{model="layout/m",stage="load"} 0.0',
        'schedocr_model_loads_total{model="layout/m"} 0.0',
        'schedocr_worker_busy_seconds_total{activity="batch",worker="w0"} 0.0',
    ]:
        assert line in text, line

    sink = PrometheusSink(workers=2, budget_bytes=4 << 30, device_index=99)  # no such GPU
    events: list[tuple[Ev, dict[str, object]]] = [
        (Ev.JOB_ARRIVED, {"job": "a", "pages": 1, "arrival_ns": 0, "deadline_ns": 15 * NS_PER_S}),
        (Ev.JOB_ARRIVED, {"job": "b", "pages": 30, "arrival_ns": 0, "deadline_ns": NS_PER_S}),
        (Ev.LOAD, {"worker": "w0", "model": "layout/m", "time_ns": 2 * NS_PER_S}),
        (Ev.ASSEMBLY, {"page": "a-p0", "attempt": 1, "time_ns": NS_PER_S // 10}),
        (Ev.QUEUES, {"tasks": {"layout": 4, "text_rec": 0}, "assembling": 1, "to_assemble": 2}),
        (Ev.WORKER_RESTARTED, {"worker": "w0"}),
        (
            Ev.BATCH_DONE,
            {
                "worker": "w0",
                "model": "layout/m",
                "size": 3,
                "wall_ns": NS_PER_S,
                "reserved_peak_bytes": 5,
            },
        ),
        (Ev.OOM, {"worker": "w0", "model": "layout/m", "size": 3}),
        (Ev.OOM, {"worker": "w0", "model": "layout/m", "size": 0}),
        (Ev.OOM, {"worker": "w0", "model": "layout/m", "size": 0}),
        (Ev.JOB_DONE, {"job": "a", "latency_ns": 3 * NS_PER_S, "on_time": True}),
        (Ev.JOB_FAILED, {"job": "b", "latency_ns": NS_PER_S, "reason": "x"}),
    ]
    for ev, fields in events:
        sink.on_event(Event(ev, 0, fields))
    text = sink.scrape()[0].decode()
    for line in [
        'schedocr_jobs_finished_total{outcome="done"} 1.0',
        'schedocr_jobs_finished_total{outcome="failed"} 1.0',
        "schedocr_jobs_on_time_total 1.0",
        "schedocr_jobs_in_flight 0.0",
        'schedocr_job_latency_seconds_count{size="short"} 1.0',
        'schedocr_batch_items_total{model="layout/m"} 3.0',
        'schedocr_ooms_total{model="layout/m",stage="run"} 1.0',
        'schedocr_ooms_total{model="layout/m",stage="load"} 2.0',
        'schedocr_worker_allocator_peak_bytes{worker="w0"} 5.0',
        "schedocr_workers 2.0",
        'schedocr_worker_busy_seconds_total{activity="batch",worker="w0"} 1.0',
        'schedocr_worker_busy_seconds_total{activity="load",worker="w0"} 2.0',
        'schedocr_job_slack_seconds_bucket{le="10.0",size="short"} 0.0',  # 15 - 3 = 12 s
        'schedocr_job_slack_seconds_bucket{le="30.0",size="short"} 1.0',
        'schedocr_queued_tasks{kind="layout"} 4.0',
        "schedocr_pages_assembling 1.0",
        "schedocr_pages_to_assemble 2.0",
        "schedocr_assembly_seconds_count 1.0",
        "schedocr_worker_restarts_total 1.0",
        'schedocr_job_latency_seconds_count{size="long"} 0.0',  # there before any long job
    ]:
        assert line in text, line


def test_a_job_ending_clears_only_its_own_pages(tmp_path: Path) -> None:
    s = Server(tmp_path)
    s.post("a.png", job="x")
    s.post("a.png", job="x-p1")  # its page ids start with "x-p" too
    s.event(Ev.JOB_FAILED, job="x", latency_ns=1, reason="boom")
    assert list(s.refs) == [PageId("x-p1-p0")]
    assert len(list((tmp_path / "spool").iterdir())) == 1


def test_a_failed_job_has_no_result_and_a_running_one_cannot_be_forgotten(
    tmp_path: Path,
) -> None:
    s = Server(tmp_path)
    s.post("a.png", job="j1")
    s.event(Ev.JOB_ARRIVED, job="j1", pages=1, deadline_ns=0)
    assert s.http.delete("/jobs/j1").status_code == 409
    s.event(Ev.JOB_FAILED, job="j1", latency_ns=1, reason="boom")
    r = s.http.get("/jobs/j1/result")
    assert r.status_code == 410 and r.json()["reason"] == "boom"


def test_a_server_that_is_draining_takes_no_jobs(tmp_path: Path) -> None:
    s = Server(tmp_path)
    s.queue.close()
    assert s.post("a.png", job="j1").status_code == 503  # type: ignore[attr-defined]
    # nothing is left behind: not in the store, not in the spool
    assert s.http.get("/jobs/j1").status_code == 404
    assert not list((tmp_path / "spool").iterdir())


def test_the_store_keeps_a_bounded_number_of_ended_jobs() -> None:
    store = JobStore(keep_ended=2)
    for n in range(4):
        job = Job.arrive(JobId(f"j{n}"), (Page(PageId(f"j{n}-p0"), JobId(f"j{n}"), 0, 1, 1),), 0)
        store.add(job)
        store.on_event(Event(Ev.JOB_DONE, 0, {"job": f"j{n}", "latency_ns": 1, "on_time": True}))
    assert [store.taken(f"j{n}") for n in range(4)] == [False, False, True, True]


def test_a_port_in_use_fails_before_the_node_starts(tmp_path: Path) -> None:
    import socket

    import pytest

    from schedocr.node.build import NodeConfig
    from schedocr.server.run import ServeConfig, serve

    with socket.create_server(("127.0.0.1", 0)) as taken:
        port = taken.getsockname()[1]
        # the catalog does not even exist: the bind must fail first
        cfg = ServeConfig(NodeConfig(tmp_path / "none.yaml", tmp_path / "none.yaml", 1), port=port)
        with pytest.raises(OSError):
            serve(cfg)


def test_sizes_are_capped_before_the_node_sees_a_job(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from schedocr.server import intake

    s = Server(tmp_path)
    assert s.post("n" * 300 + ".png", job="long").status_code == 400  # type: ignore[attr-defined]
    monkeypatch.setattr(intake, "MAX_PAGE_PIXELS", 100)
    assert s.post("a.png", job="big").status_code == 413  # type: ignore[attr-defined]
    monkeypatch.setattr(intake, "MAX_PAGE_PIXELS", 10**9)
    monkeypatch.setattr(intake, "MAX_PAGES", 1)
    assert s.post("a.png", "b.png", job="many").status_code == 413  # type: ignore[attr-defined]
    monkeypatch.setattr(intake, "MAX_PAGES", 1000)
    # each page (30 x 20) is small enough; two of them together are not
    monkeypatch.setattr(intake, "MAX_JOB_PIXELS", 900)
    assert s.post("a.png", job="light").status_code == 202  # type: ignore[attr-defined]
    s.queue.poll(0)
    s.event(Ev.JOB_FAILED, job="light", latency_ns=1, reason="x")
    s.store.forget("light")
    r: Any = s.post("a.png", "b.png", job="heavy")
    assert r.status_code == 413 and "page 2 is past it" in r.json()["error"]
    # a body of unknown size is refused before it is read
    r = s.http.post("/jobs", content=iter([b"x"]), headers={"content-type": "multipart/form-data"})
    assert r.status_code == 411
    assert not list((tmp_path / "spool").iterdir()) and s.queue.poll(0) == []


def test_a_forgotten_id_reused_is_not_evicted_by_its_old_entry() -> None:
    store = JobStore(keep_ended=1)

    def ended(job_id: str) -> None:
        job = Job.arrive(JobId(job_id), (Page(PageId(f"{job_id}-p0"), JobId(job_id), 0, 1, 1),), 0)
        store.add(job)
        store.on_event(Event(Ev.JOB_DONE, 0, {"job": job_id, "latency_ns": 1, "on_time": True}))

    ended("x")
    assert store.forget("x")
    ended("x")  # the old entry for x is still queued for eviction
    assert store.taken("x")


class _Text(str):
    """A str that can be weakly referenced."""


def test_forgetting_a_job_frees_its_documents() -> None:
    store = JobStore()
    page = Page(PageId("x-p0"), JobId("x"), 0, 1, 1)
    store.add(Job.arrive(JobId("x"), (page,), 0))
    text = _Text("text")
    held = weakref.ref(text)
    store.on_page(PageOutputs(page, {}, {}), PageDocument(text, ()))
    store.on_event(Event(Ev.JOB_DONE, 0, {"job": "x", "latency_ns": 1, "on_time": True}))
    del text
    assert held() is not None and store.forget("x")
    assert held() is None


def test_every_dataset_page_is_within_the_intake_limits() -> None:
    from schedocr.server import intake
    from schedocr_bench.cli import DATASET
    from schedocr_bench.dataset import ANNOTATIONS, load_pages

    if not (DATASET / ANNOTATIONS).exists():
        pytest.skip("no dataset here")
    pages = load_pages(DATASET)
    assert max(len(p.image.encode()) for p in pages) <= intake.MAX_NAME_BYTES
    assert max(p.width * p.height for p in pages) <= intake.MAX_PAGE_PIXELS


def test_a_failed_job_is_heard_of_once_its_status_is_asked_for() -> None:
    store = JobStore()
    for n in range(2):
        job = Job.arrive(JobId(f"j{n}"), (Page(PageId(f"j{n}-p0"), JobId(f"j{n}"), 0, 1, 1),), 0)
        store.add(job)
    store.on_event(Event(Ev.JOB_DONE, 0, {"job": "j0", "latency_ns": 1, "on_time": True}))
    store.on_event(Event(Ev.JOB_FAILED, 0, {"job": "j1", "latency_ns": 1, "reason": "x"}))
    assert store.unclaimed() == 2
    store.status("j0", 0)
    store.status("j1", 0)
    assert store.unclaimed() == 1  # j0's documents are still to be fetched
    store.result("j0", 0)
    assert store.unclaimed() == 0


def test_after_uvicorn_stops_one_more_signal_aborts() -> None:
    import signal

    from schedocr.server import run

    server = run._server_class()(__import__("uvicorn").Config(app=None), lambda: None)
    before = signal.getsignal(signal.SIGINT)
    try:
        with server.capture_signals():
            assert signal.getsignal(signal.SIGINT) == server.handle_exit
        assert signal.getsignal(signal.SIGINT) is run._abort
        assert signal.getsignal(signal.SIGTERM) is run._abort
    finally:
        for s in run.STOP_SIGNALS:
            signal.signal(s, before)


def test_every_answered_request_is_reported_with_its_route_template(tmp_path: Path) -> None:
    from schedocr.server.app import Answered

    s = Server(tmp_path)
    seen: list[Answered] = []
    http = TestClient(s.app(on_request=seen.append))
    http.post("/jobs", params={"id": "j1"}, files=[("file", ("a.png", png(), "image/png"))])
    http.get("/jobs/j1")
    http.get("/jobs/nope")
    http.get("/no/such/path")
    got = [(a.route, a.method, a.path, a.status) for a in seen]
    assert got == [
        ("/jobs", "POST", "/jobs?id=j1", 202),
        ("/jobs/{job}", "GET", "/jobs/j1", 200),
        ("/jobs/{job}", "GET", "/jobs/nope", 404),
        ("unmatched", "GET", "/no/such/path", 404),
    ]
    assert all(a.seconds >= 0 for a in seen)


def test_the_access_log_leaves_out_what_is_only_polled(caplog: pytest.LogCaptureFixture) -> None:
    from schedocr.server.app import Answered
    from schedocr.server.metrics import PrometheusSink
    from schedocr.server.run import _observer

    metrics = PrometheusSink(workers=1, budget_bytes=1, device_index=99)
    observe = _observer(metrics)
    with caplog.at_level("INFO", logger="schedocr.access"):
        for route in ("/metrics", "/ready", "/info", "/jobs"):
            observe(Answered(route, "GET", route, 200, 0.002))
        observe(Answered("/jobs", "POST", "/jobs", 202, 0.002))
        observe(Answered("/jobs", "GET", "/jobs?last=9", 500, 0.002))
    assert [r.getMessage() for r in caplog.records] == [
        "POST /jobs 202 2.0 ms",
        "GET /jobs?last=9 500 2.0 ms",
    ]
    observe(Answered("/jobs", "BREW", "/jobs", 405, 0.001))
    text = metrics.scrape()[0].decode()
    assert 'schedocr_http_requests_total{method="GET",route="/metrics",status="200"} 1.0' in text
    assert 'schedocr_http_requests_total{method="other",route="/jobs",status="405"} 1.0' in text
    assert "_created" not in text  # no series beside each counter that nothing reads


def test_device_memory_and_utilisation_come_from_nvml_when_scraped() -> None:
    from types import SimpleNamespace

    from schedocr.server import metrics as m

    nvml = SimpleNamespace(
        nvmlDeviceGetMemoryInfo=lambda h: SimpleNamespace(used=3, total=16),
        nvmlDeviceGetUtilizationRates=lambda h: SimpleNamespace(gpu=37),
    )
    device = m._DeviceMemory(99)  # no such GPU: then given a fake one
    device._nvml, device._handle = nvml, object()
    got = {f.name: f.samples[0].value for f in device.collect()}
    assert got == {
        "schedocr_gpu_memory_used_bytes": 3,
        "schedocr_gpu_memory_total_bytes": 16,
        "schedocr_gpu_utilization_ratio": 0.37,
    }


def test_the_server_log_has_an_iso_time_level_and_logger() -> None:
    import io
    import logging
    import re
    from datetime import datetime

    from schedocr.server.run import setup_logging

    root = logging.getLogger()
    before = (root.handlers[:], root.level)
    out = io.StringIO()
    try:
        setup_logging(out)
        logging.getLogger("schedocr.access").info("GET /jobs 200 1.0 ms")
        logging.getLogger("uvicorn.error").warning("Exception in ASGI application")
    finally:
        root.handlers, root.level = before[0], before[1]
    lines = out.getvalue().splitlines()
    assert [line.split(" ", 1)[1] for line in lines] == [
        "INFO schedocr.access GET /jobs 200 1.0 ms",
        "WARNING uvicorn.error Exception in ASGI application",  # uvicorn's too, same format
    ]
    when = lines[0].split(" ", 1)[0]
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}[+-]\d\d:\d\d", when)
    assert abs(datetime.fromisoformat(when).timestamp() - datetime.now().timestamp()) < 60


def test_the_server_log_tells_failures_and_server_errors(caplog: pytest.LogCaptureFixture) -> None:
    from schedocr.server.app import Answered
    from schedocr.server.metrics import PrometheusSink
    from schedocr.server.run import NotableEvents, _observer

    notable = NotableEvents()
    with caplog.at_level("INFO"):
        notable.on_event(Event(Ev.JOB_FAILED, 0, {"job": "j1", "reason": "out of memory"}))
        notable.on_event(Event(Ev.WORKER_DIED, 0, {"worker": "w0", "reason": "exit 1"}))
        notable.on_event(Event(Ev.PAGE_DONE, 0, {"page": "j2-p0", "job": "j2"}))  # not told
        _observer(PrometheusSink(1, 1, 99))(Answered("/jobs", "POST", "/jobs", 500, 0.1))
    assert [(r.levelname, r.getMessage()) for r in caplog.records] == [
        ("WARNING", "job j1 failed: out of memory"),
        ("WARNING", "worker w0 died: exit 1"),
        ("WARNING", "POST /jobs 500 100.0 ms"),
    ]


def test_uvicorn_logs_through_the_server_s_logging() -> None:
    import logging

    from schedocr.server.run import uvicorn_config

    config = uvicorn_config(Starlette())
    assert config.log_config is None  # no handlers of its own, in another format
    config.configure_logging()
    assert logging.getLogger("uvicorn.error").level == logging.WARNING


def test_a_gpu_without_utilisation_still_gives_its_memory() -> None:
    from types import SimpleNamespace

    from schedocr.server import metrics as m

    def unsupported(handle: object) -> object:
        raise RuntimeError("not supported")

    nvml = SimpleNamespace(
        nvmlDeviceGetMemoryInfo=lambda h: SimpleNamespace(used=3, total=16),
        nvmlDeviceGetUtilizationRates=unsupported,
    )
    device = m._DeviceMemory(99)
    device._nvml, device._handle = nvml, object()
    names = [f.name for f in device.collect()]
    assert names == ["schedocr_gpu_memory_used_bytes", "schedocr_gpu_memory_total_bytes"]


def test_a_stop_signal_is_only_noted_in_the_handler_and_acted_on_at_the_next_tick() -> None:
    # the handler runs wherever the main thread was: inside a write to stderr, or holding
    # the job queue's lock; logging or closing the queue there can fail or deadlock
    import asyncio
    import signal

    from schedocr.server.run import _server_class, uvicorn_config

    closed: list[bool] = []
    server = _server_class()(uvicorn_config(Starlette()), lambda: closed.append(True))
    server.handle_exit(signal.SIGINT, None)
    assert not closed and not server.should_exit
    asyncio.run(server.on_tick(0))
    assert closed == [True] and not server.should_exit  # draining: HTTP stays up
    asyncio.run(server.on_tick(1))
    assert closed == [True]  # once
    server.handle_exit(signal.SIGINT, None)
    assert server.should_exit and not server.force_exit  # a second stops the HTTP side
    server.handle_exit(signal.SIGINT, None)
    assert server.force_exit  # a third: no waiting for open connections


FIGURE = "imgs/img_in_image_box_1_2_9_8.jpg"


def _with_figure(text: str, data: bytes) -> PageDocument:
    block = Block("image", (1, 2, 9, 8), "", FIGURE)
    return PageDocument(f'{text} <img src="{FIGURE}" />', (block,), {FIGURE: data})


def test_a_page_and_its_figures_can_be_looked_at_until_the_job_is_forgotten(tmp_path: Path) -> None:
    s = Server(tmp_path)
    s.post("a.png", "b.png", job="j1")
    image, figure = "/jobs/j1/pages/1/image", f"/jobs/j1/pages/1/{FIGURE}"
    running = s.http.get(image)  # already while the job runs
    assert running.status_code == 200 and running.headers["content-type"] == "image/jpeg"
    assert PILImage.open(io.BytesIO(running.content)).size == (30, 20)
    s.done("j1", _with_figure("a", b"on page 0"), _with_figure("b", b"on page 1"))
    assert s.http.get(image).content == running.content
    assert s.http.get(figure).content == b"on page 1"
    [block] = s.http.get("/jobs/j1/result").json()["pages"][1]["blocks"]
    assert block["image"] == FIGURE

    for path in (image, figure):  # sent again only if the client has another version
        etag = s.http.get(path).headers["etag"]
        assert s.http.get(path, headers={"if-none-match": etag}).status_code == 304, path
    small = s.http.get(image, params={"px": 15})
    assert PILImage.open(io.BytesIO(small.content)).size == (15, 10)
    assert small.headers["etag"] != s.http.get(image).headers["etag"]
    for px in ("0", "1801", "x", "", "9" * 5000):
        assert s.http.get(image, params={"px": px}).status_code == 400, px
    for wrong in (
        f"/jobs/j1/pages/{'9' * 5000}/image",
        f"/jobs/j1/pages/{'9' * 5000}/imgs/x",
        "/jobs/j1/pages/x/image",
        "/jobs/j1/pages/2/image",
        "/jobs/no/pages/0/image",
        "/jobs/j1/pages/1/imgs/x",
    ):
        assert s.http.get(wrong).status_code == 404, wrong
    old = s.http.get(image).headers["etag"]
    s.http.delete("/jobs/j1")
    assert s.http.get(image).status_code == s.http.get(figure).status_code == 404
    s.post("c.png", "d.png", job="j1")  # another document under the same id
    assert s.http.get(image, headers={"if-none-match": old}).status_code == 200


def test_the_files_of_the_oldest_done_jobs_go_when_they_take_too_much(tmp_path: Path) -> None:
    size = len(png())
    s = Server(tmp_path, keep_bytes=2 * size + 50)
    s.post("a.png", job="running")
    for n in range(3):
        s.post("a.png", job=f"j{n}")
        s.done(f"j{n}", _with_figure("a", b"x" * 20))
    # 3 x (upload + 20 bytes of figure) is over the limit: j0's files went, its text did not
    for job, status in (("running", 200), ("j0", 404), ("j1", 200)):
        assert s.http.get(f"/jobs/{job}/pages/0/image").status_code == status, job
    assert s.http.get("/jobs/j0/result").status_code == 200
    assert len(list((tmp_path / "spool").iterdir())) == 3

    none_kept = Server(tmp_path / "2", keep_bytes=0)
    none_kept.post("a.png", job="j")
    none_kept.done("j", _with_figure("a", b"x"))
    assert not list((tmp_path / "2" / "spool").iterdir())


def test_a_job_the_store_drops_takes_its_files_with_it(tmp_path: Path) -> None:
    s = Server(tmp_path, keep_ended=1)
    for job in ("j0", "j1"):
        s.post("a.png", job=job)
        s.done(job, PageDocument("a", ()))
    assert s.http.get("/jobs/j0").status_code == 404
    assert len(list((tmp_path / "spool").iterdir())) == 1
    assert s.post("a.png", job="j0").status_code == 202  # type: ignore[attr-defined]


def test_figures_that_cannot_be_kept_do_not_stop_the_node(tmp_path: Path) -> None:
    s = Server(tmp_path)
    s.post("a.png", job="j1")
    [folder] = (tmp_path / "spool").iterdir()
    (folder / "figures").write_text("a file where the folder should go")
    s.done("j1", _with_figure("a", b"x"))
    assert s.http.get("/jobs/j1/result").status_code == 200
    assert s.http.get(f"/jobs/j1/pages/0/{FIGURE}").status_code == 404


def test_a_job_can_be_downloaded_with_its_figures(tmp_path: Path) -> None:
    s = Server(tmp_path)
    s.post("a.png", "b.png", job="j1")
    assert s.http.get("/jobs/j1/archive").status_code == 409
    s.done("j1", _with_figure("one", b"first"), _with_figure("two", b"second"))
    r = s.http.get("/jobs/j1/archive")
    assert r.headers["content-disposition"] == "attachment; filename*=UTF-8''j1.zip"
    with zipfile.ZipFile(io.BytesIO(r.content)) as archive:
        files = {name: archive.read(name) for name in archive.namelist()}
    name = Path(FIGURE).name  # both pages have a figure of this name
    assert files.pop("j1.md").decode() == (
        f'one <img src="imgs/0/{name}" />\n\ntwo <img src="imgs/1/{name}" />\n'
    )
    assert files == {f"imgs/0/{name}": b"first", f"imgs/1/{name}": b"second"}

    s.post("Báo cáo.png", job="j2")  # one file: the archive is named after it
    s.done("j2", PageDocument("x", ()))
    disposition = s.http.get("/jobs/j2/archive").headers["content-disposition"]
    assert disposition == "attachment; filename*=UTF-8''B%C3%A1o%20c%C3%A1o.zip"
    s.post("a.png", job="j3")
    s.event(Ev.JOB_FAILED, job="j3", latency_ns=1, reason="boom")
    assert s.http.get("/jobs/j3/archive").status_code == 410
    assert s.http.get("/jobs/none/archive").status_code == 404


def test_the_latest_jobs_are_listed_newest_first(tmp_path: Path) -> None:
    s = Server(tmp_path)
    for n in range(3):
        s.post(f"{n}.png", "more.png", job=f"j{n}")
    body = s.http.get("/jobs", params={"last": 2}).json()
    assert body["queued"] == 3 and [j["job"] for j in body["jobs"]] == ["j2", "j1"]
    assert body["jobs"][0]["files"] == ["2.png", "more.png"]
    assert abs(body["jobs"][0]["submitted"] - time.time()) < 60
    assert "jobs" not in s.http.get("/jobs").json()
    for bad in ("x", "-1", "1001", "", "9" * 5000):
        assert s.http.get("/jobs", params={"last": bad}).status_code == 400, bad


def test_the_web_interface_is_served_with_everything_it_links_to(tmp_path: Path) -> None:
    http = Server(tmp_path).http
    index = http.get("/")
    assert index.status_code == 200 and index.headers["content-type"].startswith("text/html")
    for page in (index, http.get("/ui/index.html")):  # the same page, so the same policy
        policy = page.headers["content-security-policy"]
        assert "script-src 'self';" in policy and "frame-ancestors 'none'" in policy
    linked = set(re.findall(r'(?:src|href)="(/[^"]*)"', index.text))
    seen: set[str] = set()
    while linked - seen:
        path = (linked - seen).pop()
        seen.add(path)
        r = http.get(path)
        assert r.status_code == 200, path
        assert http.get(path, headers={"if-none-match": r.headers["etag"]}).status_code == 304
        if path.endswith(".js") and "vendor" not in path:
            assert r.headers["content-type"].startswith("text/javascript")
            linked |= {f"/ui/{name}" for name in re.findall(r'from "\./([^"]+)"', r.text)}
        if path.endswith(".css"):
            folder = path.rpartition("/")[0]
            linked |= {f"{folder}/{f}" for f in re.findall(r"url\(([^)]+\.woff2)\)", r.text)}
    assert {"/ui/render.js", "/ui/metrics.js"} <= seen
    assert sum("woff2" in p for p in seen) == 20 + 12  # KaTeX's, and the page's own
    # and nothing is there that it does not use
    files = {f"/ui/{path}" for path in load_assets()}
    assert {f for f in files - seen if not f.endswith("LICENSE")} == {"/ui/index.html"}
    for outside in ("/ui/../app.py", "/ui/%2e%2e/app.py", "/ui/none.js", "/ui/"):
        assert http.get(outside).status_code == 404, outside


def test_prometheus_tells_which_models_a_worker_holds() -> None:
    from schedocr.server.metrics import PrometheusSink

    sink = PrometheusSink(2, 1, device_index=99, models=iter(["a", "b"]), worker_ids=["w0", "w1"])

    def held() -> list[str]:
        return re.findall(r"schedocr_model_loaded(\{.*\}) 1\.0", sink.scrape()[0].decode())

    assert len(re.findall(r"schedocr_model_loaded\{", sink.scrape()[0].decode())) == 4
    for worker, model in (("w0", "a"), ("w0", "b"), ("w1", "a")):
        sink.on_event(Event(Ev.LOAD, 0, {"worker": worker, "model": model, "time_ns": 1}))
    sink.on_event(Event(Ev.EVICT, 0, {"worker": "w0", "model": "a", "time_ns": 1}))
    assert held() == ['{model="b",worker="w0"}', '{model="a",worker="w1"}']
    sink.on_event(Event(Ev.WORKER_DIED, 0, {"worker": "w0", "reason": "x"}))
    assert held() == ['{model="a",worker="w1"}']


def test_a_job_has_ended_for_clients_only_once_every_other_sink_is_done_with_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A client that sees it ended may forget it and send another job with its id at once:
    a sink still to hear of the first would then take the second for it."""
    from contextlib import nullcontext
    from types import SimpleNamespace

    from schedocr.node.build import NodeConfig
    from schedocr.server import run

    order: list[str] = []

    class Node:
        catalog = SimpleNamespace(use={})
        workers = ("w0",)

        def serve(self, queue: object, sinks: list[object], start_ns: int) -> None:
            order.extend(type(sink).__name__ for sink in sinks)

    monkeypatch.setattr(run, "start_node", lambda cfg, read: nullcontext(Node()))
    monkeypatch.setattr(run, "_info", lambda cfg, node: {})
    none = tmp_path / "none.yaml"
    out, events = tmp_path / "out", tmp_path / "events.jsonl"
    run.serve(run.ServeConfig(NodeConfig(none, none, 1), port=0, out=out, events=events))
    assert order[-2:] == ["Spool", "JobStore"] and len(order) == 6


def test_page_views_are_drawn_in_another_process_and_outlive_its_death(tmp_path: Path) -> None:
    import asyncio
    import os
    import signal
    from concurrent.futures.process import BrokenProcessPool

    from schedocr.lifecycle import processes_of
    from schedocr.server.views import PageViews

    (tmp_path / "a.png").write_bytes(png())
    page = PageRef(tmp_path / "a.png")

    async def look() -> None:
        views = PageViews()
        try:
            data = await views.draw(page, 15)
            assert PILImage.open(io.BytesIO(data)).size == (15, 10)
            with pytest.raises(ValueError, match="cannot read"):  # the page's own fault
                await views.draw(PageRef(tmp_path / "none.png"), 15)
            assert views._pool is not None
            pids = [p.pid for p in processes_of(views._pool)]  # one, or two if it was slow
            assert pids and os.getpid() not in pids
            for pid in pids:
                os.kill(pid or 0, signal.SIGKILL)
            with pytest.raises(BrokenProcessPool):
                while True:  # until its death is noticed
                    await views.draw(page, 15)
            assert await views.draw(page, 15) == data
            assert views._pool is not None
            last = processes_of(views._pool)
        finally:
            views.close()
        give_up = time.monotonic() + 5  # the executor's thread reaps them, a moment later
        while any(p.is_alive() for p in last):
            assert time.monotonic() < give_up
            time.sleep(0.01)
        assert last

    asyncio.run(look())

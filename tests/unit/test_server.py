"""The HTTP API over a job queue and store, without a node: the test plays the node."""

from __future__ import annotations

import io
import weakref
from pathlib import Path

import numpy as np
import pytest
from PIL import Image as PILImage
from starlette.applications import Starlette
from starlette.testclient import TestClient

from schedocr.core.events import Ev, Event
from schedocr.core.ids import JobId, PageId
from schedocr.core.jobs import Job, Page, Slo
from schedocr.core.units import NS_PER_S
from schedocr.pages import PageRef
from schedocr.server.app import make_app
from schedocr.server.intake import Intake
from schedocr.server.jobs import JobStore, QueuedJobs
from schedocr.workflow.base import PageDocument, PageOutputs


def png(width: int = 30, height: int = 20) -> bytes:
    buf = io.BytesIO()
    PILImage.fromarray(np.full((height, width, 3), 255, np.uint8)).save(buf, format="PNG")
    return buf.getvalue()


class Server:
    def __init__(self, tmp_path: Path) -> None:
        self.now = 7 * NS_PER_S
        self.queue = QueuedJobs()
        self.store = JobStore()
        self.refs: dict[PageId, PageRef] = {}
        self.intake = Intake(tmp_path / "spool", self.refs, self.queue, self.store, Slo())
        app = make_app(self.intake, self.store, lambda: self.now, lambda: True, {"gpu": "x"})
        self.http = TestClient(app)

    def post(self, *names: str, job: str | None = None) -> object:
        files = [("file", (n, png(), "image/png")) for n in names]
        return self.http.post("/jobs", params={} if job is None else {"id": job}, files=files)

    def event(self, ev: Ev, **fields: object) -> None:
        for sink in (self.store, self.intake):
            sink.on_event(Event(ev, self.now, fields))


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
    assert len(s.queue.poll(0)) == 1
    # a refused job leaves nothing in the spool, and nothing outside it is touched
    assert len(list((tmp_path / "spool").iterdir())) == 1
    assert (tmp_path / "keep.txt").exists()


def test_a_job_follows_the_node_events_and_its_files_go_when_it_ends(tmp_path: Path) -> None:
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
    assert result["pages"] == [{"index": 0, "markdown": "# a", "blocks": []}]
    assert not list((tmp_path / "spool").iterdir()) and not s.refs
    assert s.http.get("/jobs").json() == {"queued": 0, "running": 0, "done": 1, "failed": 0}
    assert s.http.delete("/jobs/j1").status_code == 204
    assert s.http.get("/jobs/j1").status_code == 404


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
    s.event(Ev.JOB_DONE, job="x", latency_ns=1, on_time=True)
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
    http = TestClient(
        make_app(s.intake, s.store, lambda: s.now, lambda: True, {}, on_request=seen.append)
    )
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


def test_the_access_log_leaves_out_probes_and_metrics(caplog: pytest.LogCaptureFixture) -> None:
    from schedocr.server.app import Answered
    from schedocr.server.metrics import PrometheusSink
    from schedocr.server.run import _observer

    metrics = PrometheusSink(workers=1, budget_bytes=1, device_index=99)
    observe = _observer(metrics)
    with caplog.at_level("INFO", logger="schedocr.access"):
        for route, path in [("/metrics", "/metrics"), ("/ready", "/ready"), ("/jobs", "/jobs")]:
            observe(Answered(route, "GET", path, 200, 0.002))
    assert [r.getMessage() for r in caplog.records] == ["GET /jobs 200 2.0 ms"]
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

"""The HTTP API over a job queue and store, without a node: the test plays the node."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
from PIL import Image as PILImage
from starlette.testclient import TestClient

from schedocr.core.events import Ev, Event
from schedocr.core.ids import PageId
from schedocr.core.jobs import Slo
from schedocr.core.units import NS_PER_S
from schedocr.node.render import PageRef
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
    assert r.json() == {"job": "j1", "pages": 2, "deadline_s": 7 + 10 + 2 * 5}  # type: ignore[attr-defined]
    [job] = s.queue.poll(0)
    assert job.arrival_ns == 7 * NS_PER_S and [p.width for p in job.pages] == [30, 30]
    assert s.refs[PageId("j1-p1")].path.name == "b.png"
    assert s.http.get("/jobs/j1").json()["state"] == "queued"


def test_bad_requests_are_refused(tmp_path: Path) -> None:
    s = Server(tmp_path)
    assert s.post("a.png", job="j1").status_code == 202  # type: ignore[attr-defined]
    assert s.post("a.png", job="j1").status_code == 409  # type: ignore[attr-defined]
    assert s.post("a.png", job="../x").status_code == 400  # type: ignore[attr-defined]
    assert s.post("a.txt").status_code == 415  # type: ignore[attr-defined]
    assert s.http.post("/jobs").status_code == 400
    assert s.http.get("/jobs/nope").status_code == 404
    assert len(s.queue.poll(0)) == 1
    # a refused job leaves nothing in the spool
    assert [p.name for p in (tmp_path / "spool").iterdir()] == ["j1"]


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
    assert not (tmp_path / "spool" / "j1").exists() and not s.refs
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

    sink = PrometheusSink(workers=2, budget_bytes=4 << 30, device_index=99)  # no such GPU
    for ev, fields in [
        (Ev.JOB_ARRIVED, {"job": "a", "pages": 1}),
        (Ev.JOB_ARRIVED, {"job": "b", "pages": 30}),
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
        (Ev.JOB_DONE, {"job": "a", "latency_ns": 3 * NS_PER_S, "on_time": True}),
        (Ev.JOB_FAILED, {"job": "b", "latency_ns": NS_PER_S, "reason": "x"}),
    ]:
        sink.on_event(Event(ev, 0, fields))
    text = sink.scrape()[0].decode()
    for line in [
        'schedocr_jobs_finished_total{outcome="done"} 1.0',
        'schedocr_jobs_finished_total{outcome="failed"} 1.0',
        "schedocr_jobs_on_time_total 1.0",
        "schedocr_jobs_in_flight 0.0",
        'schedocr_job_latency_seconds_count{size="short"} 1.0',
        'schedocr_batch_items_total{model="layout/m"} 3.0',
        'schedocr_ooms_total{model="layout/m"} 1.0',
        'schedocr_worker_allocator_peak_bytes{worker="w0"} 5.0',
        "schedocr_workers 2.0",
    ]:
        assert line in text, line

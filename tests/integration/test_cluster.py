"""Phase 2 end to end without a GPU: a dispatcher process loop and nodes with fake workers,
over ZeroMQ on localhost."""

from __future__ import annotations

import json
import threading
import time
from collections import Counter
from pathlib import Path

import numpy as np
import zmq

import fakes
from helpers import job, profile
from schedocr.bench.dispatch import dispatch_trace
from schedocr.bench.metrics import compute
from schedocr.bench.trace import Trace, TraceJob, TracePage
from schedocr.cluster.link import DispatcherLink
from schedocr.cluster.protocol import Ack, Assign, Ended, Report, decode, encode
from schedocr.config.loader import load_catalog
from schedocr.core.events import Ev, Event
from schedocr.core.ids import JobId, PageId, WorkerId
from schedocr.core.jobs import Job, Page
from schedocr.core.kinds import TaskKind
from schedocr.core.profile import ProfileSet
from schedocr.core.report import NodeReport
from schedocr.eventlog import EventLog, read_events
from schedocr.node.assembly import InlineAssembly
from schedocr.node.loop import Node
from schedocr.node.pool import InProcessPool
from schedocr.node.render import PageImages, PageRef
from schedocr.planner.planner import Planner, WorkerSpec
from schedocr.planner.policies import BASELINES, make_policies
from schedocr.worker.worker import Worker
from schedocr.workflow.ppstructure.workflow import PPStructureV3

MS = 1_000_000
S = 1000 * MS
PROFILES = ProfileSet("test", 50, [profile(k, "fake", max_batch=4) for k in TaskKind])


def blank(page: Page) -> np.ndarray:
    return np.full((page.height, page.width, 3), 255, dtype=np.uint8)


def planner(catalog: Path) -> Planner:
    specs = [WorkerSpec(WorkerId("w0"), 1000)]
    policies = make_policies(PROFILES, **BASELINES["P"])
    return Planner(PPStructureV3(), PROFILES, load_catalog(catalog).use, specs, policies)


def trace(jobs: int) -> Trace:
    page = TracePage("p.png", 200, 200)
    return Trace(tuple(TraceJob(f"j{i}", i * 20 * MS, (page, page)) for i in range(jobs)))


def start_node(name: str, address: str, catalog: Path) -> threading.Thread:
    cat = load_catalog(catalog)
    worker = Worker(WorkerId("w0"), fakes.FakeRuntime(), cat.models, PPStructureV3())
    pool = InProcessPool([worker])
    refs: dict[PageId, PageRef] = {}

    def serve() -> None:
        link = DispatcherLink(address, name, refs, report_every_ns=100 * MS)
        images, assembly = PageImages(blank), InlineAssembly(fakes.FakeAssembler())
        try:
            node = Node(planner(catalog), pool, images, assembly, lambda p, d: None, name=name)
            node.serve(link)
        finally:
            images.close()
            assembly.close()
            link.close()

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    return thread


def ends(out: Path) -> dict[str, str]:
    return {e["job"]: e["node"] for e in read_events(out / "events.jsonl", Ev.JOB_DONE)}


def test_jobs_are_spread_over_nodes_and_all_finish(tmp_path: Path) -> None:
    catalog = fakes.fake_catalog(tmp_path / "models.yaml")
    address = "tcp://127.0.0.1:5611"
    nodes = [start_node(n, address, catalog) for n in ("a", "b")]
    out = tmp_path / "dispatch"
    dispatch_trace(trace(6), tmp_path, ["a", "b"], "rr", address.replace("127.0.0.1", "*"), out)
    for t in nodes:
        t.join(timeout=10)
        assert not t.is_alive()  # stopped by the dispatcher
    done = ends(out)
    assert sorted(done) == [f"j{i}" for i in range(6)]
    assert sorted(done.values()).count("a") == 3  # round-robin
    routed = list(read_events(out / "events.jsonl", Ev.JOB_ROUTED))
    assert len(routed) == 6


def test_jobs_of_a_silent_node_move_to_a_live_one(tmp_path: Path) -> None:
    catalog = fakes.fake_catalog(tmp_path / "models.yaml")
    address = "tcp://127.0.0.1:5612"
    live = start_node("a", address, catalog)
    # "b" reports once, then never again and never answers
    ctx = zmq.Context()
    silent = ctx.socket(zmq.DEALER)
    silent.setsockopt(zmq.IDENTITY, b"b")
    silent.setsockopt(zmq.LINGER, 0)
    silent.connect(address)
    silent.send(encode(Report(NodeReport("b", 0, (), (), None, 0.0, 0))))
    out = tmp_path / "dispatch"
    try:
        dispatch_trace(trace(4), tmp_path, ["a", "b"], "rr", address.replace("127.0.0.1", "*"),
                       out, down_after_ns=300 * MS)  # fmt: skip
    finally:
        silent.close()
        ctx.term()
    live.join(timeout=10)
    assert set(ends(out).values()) == {"a"} and len(ends(out)) == 4
    events = list(read_events(out / "events.jsonl"))
    assert [e["node"] for e in events if e["ev"] == Ev.NODE_DOWN] == ["b"]
    routed_to_b = [e["job"] for e in events if e["ev"] == Ev.JOB_ROUTED and e["node"] == "b"]
    assert routed_to_b  # some went to b first, then moved


def test_the_node_link_ignores_a_job_it_holds_and_resends_endings_until_acked() -> None:
    ctx = zmq.Context()
    router = ctx.socket(zmq.ROUTER)
    port = router.bind_to_random_port("tcp://127.0.0.1")
    link = DispatcherLink(f"tcp://127.0.0.1:{port}", "n0", {}, report_every_ns=10)
    try:

        def received() -> list[object]:
            got: list[object] = []
            while router.poll(200):
                got.append(decode(router.recv_multipart()[1]))
            return got

        empty = NodeReport("n0", 0, (), (), None, 0.0, 0)
        link.poll(0, lambda: empty)
        assert isinstance(received()[0], Report)
        late = Assign(job("j1"), -5, {})  # already 5 ns late when routed
        for _ in range(2):  # the second time from a dispatcher that lost track of it
            router.send_multipart([b"n0", encode(late)])
        time.sleep(0.2)
        [taken] = link.poll(1, lambda: empty)
        assert taken.deadline_ns == 1 - 5  # keeps its real deadline
        assert taken.deadline_ns - taken.arrival_ns == late.job.deadline_ns - late.job.arrival_ns
        link.ended(JobId("j1"), "job_done", 2)
        assert [m for m in received() if isinstance(m, Ended)] == [Ended("j1", "job_done")]
        link.poll(20, lambda: empty)  # next report: not acknowledged, so sent again
        assert Ended("j1", "job_done", 18) in received()
        router.send_multipart([b"n0", encode(Ack("j1"))])
        time.sleep(0.2)
        link.poll(40, lambda: empty)
        assert not [m for m in received() if isinstance(m, Ended)]
    finally:
        link.close()
        router.close()
        ctx.term()


def test_a_resumed_dispatcher_takes_over_without_running_anything_twice(tmp_path: Path) -> None:
    """The first dispatcher logged three arrivals, routed j0 and j1 to node a, saw j0 end,
    and died. The one that takes over must not route j0 or j1 again, must log every arrival
    exactly once, and must not mark the nodes down for having reported before its clock."""
    catalog = fakes.fake_catalog(tmp_path / "models.yaml")
    address = "tcp://127.0.0.1:5613"
    out = tmp_path / "dispatch"
    jobs = trace(6)
    full = {j.job: Job.arrive(JobId(j.job), tuple(
        Page(PageId(f"{j.job}-p{i}"), JobId(j.job), i, 200, 200) for i in range(2)), j.at_ns)
        for j in jobs.jobs}  # fmt: skip
    out.mkdir()
    (out / "config.json").write_text(json.dumps({"clock_start_unix_ns": time.time_ns() - S}))
    with EventLog(out / "events.jsonl", "old") as log:
        for j in ("j0", "j1", "j2"):
            log.write(Event(Ev.JOB_ARRIVED, 0, {"job": j, "pages": 2, "deadline_ns": 20 * S}))
        log.write(Event(Ev.JOB_DONE, 1, {"job": "j0", "latency_ns": 1, "on_time": True}))

    nodes = [start_node(n, address, catalog) for n in ("a", "b")]
    # the old dispatcher: it hands j1 to a, then dies
    ctx = zmq.Context()
    old = ctx.socket(zmq.ROUTER)
    old.setsockopt(zmq.LINGER, 1000)
    old.bind(address.replace("127.0.0.1", "*"))
    while old.recv_multipart()[0] != b"a":  # until a has reported
        pass
    refs = {p.page_id: PageRef(tmp_path / "p.png", 0) for p in full["j1"].pages}
    old.send_multipart([b"a", encode(Assign(full["j1"], 20 * S, refs))])
    time.sleep(0.2)
    old.close()
    ctx.term()

    dispatch_trace(jobs, tmp_path, ["a", "b"], "rr", address.replace("127.0.0.1", "*"), out,
                   resume=True)  # fmt: skip
    for t in nodes:
        t.join(timeout=10)
        assert not t.is_alive()
    events = list(read_events(out / "events.jsonl"))
    count = Counter((e["ev"], e["job"]) for e in events if "job" in e)
    assert all(count[(Ev.JOB_ARRIVED, f"j{i}")] == 1 for i in range(6))
    assert all(count[(Ev.JOB_DONE, f"j{i}")] == 1 for i in range(6))
    routed = {e["job"] for e in events if e["ev"] == Ev.JOB_ROUTED}
    assert routed == {"j2", "j3", "j4", "j5"}
    assert not [e for e in events if e["ev"] == Ev.NODE_DOWN]
    assert compute(events).jobs_done == 6


def test_a_node_goes_on_while_the_dispatcher_is_gone() -> None:
    link = DispatcherLink("tcp://127.0.0.1:5614", "n0", {}, report_every_ns=0)  # nobody there
    empty = NodeReport("n0", 0, (), (), None, 0.0, 0)
    try:
        start = time.monotonic()
        for i in range(200):  # far more messages than the send queue holds
            link.ended(JobId(f"j{i}"), "job_done", i)
            link.poll(i, lambda: empty)
        assert time.monotonic() - start < 5  # never blocked
    finally:
        link.close()

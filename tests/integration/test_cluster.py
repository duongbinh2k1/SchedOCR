"""Phase 2 end to end without a GPU: a dispatcher process loop and nodes with fake workers,
over ZeroMQ on localhost."""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np
import zmq

import fakes
from helpers import profile
from schedocr.bench.trace import Trace, TraceJob, TracePage
from schedocr.cluster.link import DispatcherLink
from schedocr.cluster.protocol import Report, encode
from schedocr.cluster.server import dispatch_trace
from schedocr.config.loader import load_catalog
from schedocr.core.events import Ev
from schedocr.core.ids import PageId, WorkerId
from schedocr.core.jobs import Page
from schedocr.core.kinds import TaskKind
from schedocr.core.profile import ProfileSet
from schedocr.core.report import NodeReport
from schedocr.eventlog import read_events
from schedocr.node.assembly import InlineAssembly
from schedocr.node.loop import Node
from schedocr.node.pool import InProcessPool
from schedocr.node.render import PageImages, PageRef
from schedocr.planner.planner import Planner, WorkerSpec
from schedocr.planner.policies import BASELINES, make_policies
from schedocr.worker.worker import Worker
from schedocr.workflow.ppstructure.workflow import PPStructureV3

MS = 1_000_000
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

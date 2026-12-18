from __future__ import annotations

import itertools
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import fakes
from helpers import PagesSink, job, profile
from schedocr.config.loader import load_catalog
from schedocr.core.commands import Result
from schedocr.core.events import Ev, Event
from schedocr.core.ids import WorkerId
from schedocr.core.jobs import Page
from schedocr.core.kinds import TaskKind
from schedocr.core.profile import ProfileSet
from schedocr.eventlog import EventLog, read_events
from schedocr.node.assembly import Assembly, InlineAssembly
from schedocr.node.loop import STALL_NS, Node
from schedocr.node.pool import InProcessPool, WorkerPool
from schedocr.node.render import PageImages
from schedocr.node.sinks import LogSink, NodeSink
from schedocr.node.sources import NOTHING_DUE_MS, Arrival, ScheduledJobs
from schedocr.planner.planner import Planner, WorkerSpec
from schedocr.planner.policies import BASELINES, make_policies
from schedocr.worker.worker import Worker
from schedocr.workflow.base import NeedsTasks, PageDocument, PageOutputs
from schedocr.workflow.ppstructure.workflow import PPStructureV3

PROFILES = ProfileSet("test", 50, [profile(k, "fake", max_batch=4) for k in TaskKind])


def blank(page: Page) -> np.ndarray:
    return np.full((page.height, page.width, 3), 255, dtype=np.uint8)


def fake_planner(catalog: Path, workers: list[WorkerId], residency: str = "lru") -> Planner:
    cat = load_catalog(catalog)
    specs = [WorkerSpec(w, 1000, PROFILES.context_bytes) for w in workers]
    policies = make_policies(PROFILES, **{**BASELINES["B1"], "residency": residency})
    return Planner(PPStructureV3(), PROFILES, cat.use, specs, policies)


Done = list[tuple[PageOutputs, PageDocument]]


def run(
    pool: WorkerPool,
    catalog: Path,
    log: Path,
    jobs: int = 3,
    assembly: Assembly | None = None,
    read: Callable[[Page], np.ndarray] = blank,
    sinks: Sequence[NodeSink] = (),
) -> Done:
    sink = PagesSink()
    planner = fake_planner(catalog, list(pool.workers))
    arrivals = [Arrival(i * 1_000_000, job(f"j{i}", pages=2, size=200)) for i in range(jobs)]
    images = PageImages(read)
    assembly = assembly or InlineAssembly(fakes.FakeAssembler())
    try:
        with EventLog(log, "test") as events:
            # a clock that advances a fixed step per reading keeps in-process runs deterministic
            ticks = itertools.count(0, 100_000)
            node = Node(
                planner,
                pool,
                images,
                assembly,
                clock=lambda: next(ticks),
            )
            node.serve(ScheduledJobs(arrivals), [sink, LogSink(events), *sinks])
    finally:
        images.close()
        assembly.close()
    return sink.pages


def test_the_node_runs_jobs_to_completion_and_logs_them(tmp_path: Path) -> None:
    catalog = fakes.fake_catalog(tmp_path / "models.yaml")
    cat = load_catalog(catalog)
    worker = Worker(WorkerId("w0"), fakes.FakeRuntime(), cat.models, PPStructureV3())
    finished = run(InProcessPool([worker]), catalog, tmp_path / "events.jsonl")
    assert sorted(str(p.page.page_id) for p, _ in finished) == [
        f"j{i}-p{k}" for i in range(3) for k in range(2)
    ]
    # layout, det, table, formula, 2 lines, and the recognition assembly asked for
    assert all(len(p.outputs) == 7 for p, _ in finished)
    assert all(d.markdown == "x\nx\nx" for _, d in finished)
    attempts = list(read_events(tmp_path / "events.jsonl", Ev.ASSEMBLY))
    assert sorted(e["attempt"] for e in attempts) == [1] * 6 + [2] * 6
    done = read_events(tmp_path / "events.jsonl", Ev.JOB_DONE)
    assert [e["job"] for e in done] == ["j0", "j1", "j2"]
    [end] = read_events(tmp_path / "events.jsonl", Ev.RUN_END)
    assert end["ts_ns"] > 0


def test_each_page_image_is_sent_once_and_dropped_after(tmp_path: Path) -> None:
    catalog = fakes.fake_catalog(tmp_path / "models.yaml")
    cat = load_catalog(catalog)
    worker = Worker(WorkerId("w0"), fakes.FakeRuntime(), cat.models, PPStructureV3())
    sent: list[str] = []
    put_page = worker.put_page

    def spy(page_id, image):  # type: ignore[no-untyped-def]
        sent.append(page_id)
        put_page(page_id, image)

    worker.put_page = spy  # type: ignore[method-assign]
    done = run(InProcessPool([worker]), catalog, tmp_path / "events.jsonl")
    assert sorted(sent) == sorted(set(sent)) and len(sent) == 6
    # releases ride on the worker's next request: what it still holds are pages that
    # finished after its last request, never a page in flight, and not every page
    held = set(worker._pages)
    assert held <= {p.page.page_id for p, _ in done} and len(held) < len(sent)


class FailsOnFirstPages(fakes.FakeAssembler):
    """Assembly raises for every page 0, once it has all its tasks."""

    def assemble(self, page: PageOutputs, image: np.ndarray, *, final: bool = False) -> Any:
        result = super().assemble(page, image, final=final)
        if not isinstance(result, NeedsTasks) and str(page.page.page_id).endswith("p0"):
            raise RuntimeError("boom")
        return result


def test_an_assembly_error_fails_its_job_and_the_run_goes_on(tmp_path: Path) -> None:
    catalog = fakes.fake_catalog(tmp_path / "models.yaml")
    cat = load_catalog(catalog)
    worker = Worker(WorkerId("w0"), fakes.FakeRuntime(), cat.models, PPStructureV3())
    log = tmp_path / "events.jsonl"
    finished = run(InProcessPool([worker]), catalog, log, jobs=2,
                   assembly=InlineAssembly(FailsOnFirstPages()))  # fmt: skip
    assert finished == []  # page 0 of every job fails, and its sibling goes with it
    failed = {e["job"] for e in read_events(log, Ev.JOB_FAILED)}
    assert failed == {"j0", "j1"}


class NeverAnswers(InProcessPool):
    def receive(self, timeout_ms: int) -> list[Result]:
        return []


def test_a_run_that_stops_progressing_ends_with_an_error(tmp_path: Path) -> None:
    catalog = fakes.fake_catalog(tmp_path / "models.yaml")
    cat = load_catalog(catalog)
    pool = NeverAnswers([Worker(WorkerId("w0"), fakes.FakeRuntime(), cat.models, PPStructureV3())])
    planner = fake_planner(catalog, list(pool.workers))
    ticks = itertools.count(0, STALL_NS // 100)
    node = Node(planner, pool, PageImages(blank), InlineAssembly(fakes.FakeAssembler()),
                clock=lambda: next(ticks))  # fmt: skip
    # its one batch never answers: the limit while a batch runs applies, not the idle one
    with pytest.raises(RuntimeError, match="no progress for 1800 s"):
        node.serve(ScheduledJobs([Arrival(0, job("j0", pages=1, size=200))]))


@pytest.mark.parametrize("bad", ["j1-p0", "j1-p1"])  # the first page: its sibling too
def test_an_unreadable_page_fails_its_job_and_the_run_goes_on(tmp_path: Path, bad: str) -> None:
    catalog = fakes.fake_catalog(tmp_path / "models.yaml")
    cat = load_catalog(catalog)
    worker = Worker(WorkerId("w0"), fakes.FakeRuntime(), cat.models, PPStructureV3())

    def read(page: Page) -> np.ndarray:
        if page.page_id == bad:
            raise ValueError("truncated file")
        return blank(page)

    log = tmp_path / "events.jsonl"
    finished = run(InProcessPool([worker]), catalog, log, read=read)
    assert {p.page.job_id for p, _ in finished} == {"j0", "j2"}
    [failed] = read_events(log, Ev.JOB_FAILED)
    assert failed["job"] == "j1" and "truncated file" in failed["reason"]
    assert [e["job"] for e in read_events(log, Ev.JOB_DONE)] == ["j0", "j2"]


class Recorder:
    def __init__(self) -> None:
        self.seen: list[str] = []

    def on_event(self, event: Event) -> None:
        if event.ev in (Ev.PAGE_DONE, Ev.JOB_DONE):
            self.seen.append(f"{event.ev} {event.fields.get('page', event.fields['job'])}")

    def on_page(self, page: PageOutputs, doc: PageDocument) -> None:
        self.seen.append(f"document {page.page.page_id}")


def test_sinks_get_a_page_s_document_before_its_events(tmp_path: Path) -> None:
    catalog = fakes.fake_catalog(tmp_path / "models.yaml")
    cat = load_catalog(catalog)
    worker = Worker(WorkerId("w0"), fakes.FakeRuntime(), cat.models, PPStructureV3())
    recorder = Recorder()
    run(InProcessPool([worker]), catalog, tmp_path / "events.jsonl", jobs=1, sinks=[recorder])
    seen = recorder.seen
    for page in ("j0-p0", "j0-p1"):
        assert seen.index(f"document {page}") < seen.index(f"page_done {page}")
    assert seen[-1] == "job_done j0"


def test_scheduled_jobs_come_in_time_order() -> None:
    source = ScheduledJobs([Arrival(20, job("b")), Arrival(10, job("a"))])
    assert source.wait_ms(0) == 0 and source.poll(5) == []
    assert [j.job_id for j in source.poll(15)] == ["a"]
    assert [j.job_id for j in source.poll(25)] == ["b"]
    assert source.finished and source.wait_ms(30) == NOTHING_DUE_MS

from __future__ import annotations

import itertools
from collections.abc import Callable, Sequence
from concurrent.futures import Future
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import fakes
from helpers import PagesSink, job, profile
from schedocr.config.loader import load_catalog
from schedocr.core.commands import Result, Run, WorkerDied
from schedocr.core.events import Ev, Event
from schedocr.core.ids import WorkerId
from schedocr.core.jobs import Job, Page
from schedocr.core.kinds import TaskKind
from schedocr.core.profile import ProfileSet
from schedocr.core.units import NS_PER_S
from schedocr.eventlog import EventLog, read_events
from schedocr.node.assembly import Assembled, Assembly, InlineAssembly
from schedocr.node.images import PageImages
from schedocr.node.loop import (
    MAX_ASSEMBLY_ATTEMPTS,
    MAX_RESTARTS,
    RESTART_WINDOW_NS,
    STALL_NS,
    Node,
)
from schedocr.node.pool import InProcessPool, ProcessPool
from schedocr.node.sinks import LogSink, NodeSink
from schedocr.node.sources import NOTHING_DUE_MS, Arrival, ScheduledJobs
from schedocr.planner.planner import Planner, WorkerSpec
from schedocr.planner.policies import BASELINES, make_policies
from schedocr.worker.process import LOAD_TIMEOUT_S
from schedocr.worker.protocol import Request
from schedocr.worker.worker import Worker
from schedocr.workflow.base import NeedsTasks, PageDocument, PageOutputs, TaskRequest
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
    pool: InProcessPool | ProcessPool,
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


class ResubmittedJob:
    """Job "a" once; when it has failed, the client sends job "a" again."""

    def __init__(self) -> None:
        self.due = [job("a", pages=2)]
        self.resubmitted = False

    @property
    def finished(self) -> bool:
        return self.resubmitted and not self.due

    def poll(self, now_ns: int) -> list[Job]:
        due, self.due = self.due, []
        return due

    def wait_ms(self, now_ns: int) -> int:
        return 1


class SlowFirstPage:
    """The first assembly of a-p0 stays pending; the first final one of a-p1 fails."""

    def __init__(self) -> None:
        self.held: Future[Assembled] | None = None
        self.failed = False

    def warm_up(self) -> None:
        pass

    def close(self) -> None:
        pass

    def submit(self, page: PageOutputs, image: np.ndarray, final: bool) -> Future[Assembled]:
        future: Future[Assembled] = Future()
        page_id = page.page.page_id
        if page_id == "a-p0" and self.held is None:
            self.held = future
        elif page_id == "a-p1" and self.held is not None and not self.failed:
            self.failed = True
            future.set_exception(RuntimeError("boom"))
        else:
            future.set_result(Assembled(PageDocument(f"new {page_id}", ()), 1))
        return future


class Resubmits:
    """Sends job "a" again once it failed, and then lets the old page's assembly finish."""

    def __init__(self, source: ResubmittedJob, assembly: SlowFirstPage) -> None:
        self.source, self.assembly = source, assembly

    def on_event(self, event: Event) -> None:
        if event.ev is Ev.JOB_FAILED:
            self.source.due.append(job("a", pages=2))
            self.source.resubmitted = True
        held = self.assembly.held
        if event.ev is Ev.JOB_ARRIVED and self.source.resubmitted and held and not held.done():
            held.set_result(Assembled(PageDocument("stale", ()), 1))

    def on_page(self, page: PageOutputs, document: PageDocument) -> None:
        pass


def test_a_failed_job_s_late_assembly_does_not_reach_a_new_job_with_its_id(
    tmp_path: Path,
) -> None:
    catalog = fakes.fake_catalog(tmp_path / "models.yaml")
    cat = load_catalog(catalog)
    worker = Worker(WorkerId("w0"), fakes.FakeRuntime(), cat.models, PPStructureV3())
    source, assembly, sink = ResubmittedJob(), SlowFirstPage(), PagesSink()
    images = PageImages(blank)
    try:
        node = Node(fake_planner(catalog, [WorkerId("w0")]), InProcessPool([worker]), images,
                    assembly)  # fmt: skip
        node.serve(source, [Resubmits(source, assembly), sink])
    finally:
        images.close()
    assert assembly.held is not None and assembly.held.done()
    assert sorted(d.markdown for _, d in sink.pages) == ["new a-p0", "new a-p1"]


class CrashingAssembly(InlineAssembly):
    """Assembles inline, but the "process" dies under the first assembly of every page, and
    under every assembly of the pages of job ``poison``."""

    def __init__(self, poison: str) -> None:
        super().__init__(fakes.FakeAssembler())
        self.poison = poison
        self.seen: set[str] = set()

    def submit(self, page: PageOutputs, image: np.ndarray, final: bool) -> Future[Assembled]:
        page_id = str(page.page.page_id)
        if page_id not in self.seen or page.page.job_id == self.poison:
            self.seen.add(page_id)
            future: Future[Assembled] = Future()
            future.set_exception(BrokenProcessPool("a process died"))
            return future
        return super().submit(page, image, final)


def test_pages_of_a_dead_assembly_process_are_assembled_again_once(tmp_path: Path) -> None:
    catalog = fakes.fake_catalog(tmp_path / "models.yaml")
    cat = load_catalog(catalog)
    worker = Worker(WorkerId("w0"), fakes.FakeRuntime(), cat.models, PPStructureV3())
    log = tmp_path / "events.jsonl"
    finished = run(InProcessPool([worker]), catalog, log, jobs=3,
                   assembly=CrashingAssembly(poison="j1"))  # fmt: skip
    # every page lived through one death of its process; only j1, whose pages kill the
    # process each time, fails
    assert sorted(str(p.page.job_id) for p, _ in finished) == ["j0", "j0", "j2", "j2"]
    assert {e["job"] for e in read_events(log, Ev.JOB_FAILED)} == {"j1"}


class PoolFuture(Future[Assembled]):
    """Not done at the first look: the pool works when a page has been waiting a pass."""

    def __init__(self, pool: DyingPool) -> None:
        super().__init__()
        self.pool = pool
        self.looked = False

    def done(self) -> bool:
        if self.looked:
            self.pool.work()
        self.looked = True
        return super().done()


class DyingPool:
    """Like a process pool: the pages in flight are assembled together, and if one of them
    is a page of a ``poison`` job, the process dies and every page in flight fails with it."""

    def __init__(self, *poison: str) -> None:
        self.assembler = fakes.FakeAssembler()
        self.poison = set(poison)
        self.pending: list[tuple[PoolFuture, PageOutputs, bool]] = []

    def warm_up(self) -> None:
        pass

    def close(self) -> None:
        pass

    def submit(self, page: PageOutputs, image: np.ndarray, final: bool) -> Future[Assembled]:
        future = PoolFuture(self)
        self.pending.append((future, page, final))
        return future

    def work(self) -> None:
        batch, self.pending = self.pending, []
        dies = any(page.page.job_id in self.poison for _, page, _ in batch)
        for future, page, final in batch:
            if dies:
                future.set_exception(BrokenProcessPool("a process died"))
            else:
                image = np.zeros((1, 1, 3), dtype=np.uint8)
                result = self.assembler.assemble(page, image, final=final)
                future.set_result(Assembled(result, 1))


def test_a_page_that_kills_its_assembly_process_fails_only_its_own_job(tmp_path: Path) -> None:
    catalog = fakes.fake_catalog(tmp_path / "models.yaml")
    cat = load_catalog(catalog)
    worker = Worker(WorkerId("w0"), fakes.FakeRuntime(), cat.models, PPStructureV3())
    log = tmp_path / "events.jsonl"
    finished = run(InProcessPool([worker]), catalog, log, jobs=3, assembly=DyingPool("j1"))
    assert sorted(str(p.page.job_id) for p, _ in finished) == ["j0", "j0", "j2", "j2"]
    assert {e["job"] for e in read_events(log, Ev.JOB_FAILED)} == {"j1"}


@pytest.mark.parametrize("poison", list(itertools.combinations([f"j{i}" for i in range(5)], 2)))
def test_a_page_cleared_alone_is_not_failed_by_a_later_crash(
    tmp_path: Path, poison: tuple[str, str]
) -> None:
    # every page asks for more tasks once, so it is assembled again after a solo retry
    catalog = fakes.fake_catalog(tmp_path / "models.yaml")
    cat = load_catalog(catalog)
    worker = Worker(WorkerId("w0"), fakes.FakeRuntime(), cat.models, PPStructureV3())
    log = tmp_path / "events.jsonl"
    run(InProcessPool([worker]), catalog, log, jobs=5, assembly=DyingPool(*poison))
    assert {e["job"] for e in read_events(log, Ev.JOB_FAILED)} == set(poison)


class FinishesWhileLookedAt(Future[Assembled]):
    """Not done at the first look, done from the second on: a process finishing the page
    between two looks of the loop."""

    def __init__(self, result: Assembled) -> None:
        super().__init__()
        self.result_ = result
        self.looks = 0

    def done(self) -> bool:
        self.looks += 1
        if self.looks == 2:
            self.set_result(self.result_)
        return super().done()


class LateAssembly(InlineAssembly):
    def submit(self, page: PageOutputs, image: np.ndarray, final: bool) -> Future[Assembled]:
        return FinishesWhileLookedAt(super().submit(page, image, final).result())


def test_an_assembly_that_finishes_while_the_loop_looks_is_not_lost(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("schedocr.node.loop.STALL_NS", 50_000_000)  # a lost page: fail fast
    catalog = fakes.fake_catalog(tmp_path / "models.yaml")
    cat = load_catalog(catalog)
    worker = Worker(WorkerId("w0"), fakes.FakeRuntime(), cat.models, PPStructureV3())
    finished = run(InProcessPool([worker]), catalog, tmp_path / "events.jsonl", jobs=2,
                   assembly=LateAssembly(fakes.FakeAssembler()))  # fmt: skip
    assert len(finished) == 4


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


class NeverFinishes(InlineAssembly):
    def submit(self, page: PageOutputs, image: np.ndarray, final: bool) -> Future[Assembled]:
        return Future()


def test_with_no_batch_running_the_shorter_stall_limit_applies(tmp_path: Path) -> None:
    catalog = fakes.fake_catalog(tmp_path / "models.yaml")
    cat = load_catalog(catalog)
    pool = InProcessPool([Worker(WorkerId("w0"), fakes.FakeRuntime(), cat.models, PPStructureV3())])
    ticks = itertools.count(0, STALL_NS // 100)
    node = Node(fake_planner(catalog, list(pool.workers)), pool, PageImages(blank),
                NeverFinishes(fakes.FakeAssembler()), clock=lambda: next(ticks))  # fmt: skip
    with pytest.raises(RuntimeError, match="no progress for 300 s"):
        node.serve(ScheduledJobs([Arrival(0, job("j0", pages=1, size=200))]))


class AsksUntilTheLast(fakes.FakeAssembler):
    """Asks for more tasks every time it may."""

    def __init__(self) -> None:
        self.finals: list[bool] = []

    def assemble(self, page: PageOutputs, image: np.ndarray, *, final: bool = False) -> Any:
        self.finals.append(final)
        more = TaskRequest(TaskKind.TEXT_REC, (0, 0, 10, 10), {"assembly": True})
        return PageDocument("done", ()) if final else NeedsTasks((more,))


def test_the_last_assembly_of_a_page_is_told_so(tmp_path: Path) -> None:
    catalog = fakes.fake_catalog(tmp_path / "models.yaml")
    cat = load_catalog(catalog)
    worker = Worker(WorkerId("w0"), fakes.FakeRuntime(), cat.models, PPStructureV3())
    assembler = AsksUntilTheLast()
    finished = run(InProcessPool([worker]), catalog, tmp_path / "events.jsonl", jobs=1,
                   assembly=InlineAssembly(assembler))  # fmt: skip
    assert [d.markdown for _, d in finished] == ["done", "done"]
    assert sorted(assembler.finals) == sorted(([False] * (MAX_ASSEMBLY_ATTEMPTS - 1) + [True]) * 2)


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
    # an image read before its sibling failed the job was not sent, so none is left behind
    assert not [p for p in worker._pages if p.startswith("j1")]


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


def test_queue_lengths_are_reported_when_they_change_and_at_most_so_often(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from schedocr.node import loop

    every = 2_000_000  # 20 clock readings
    monkeypatch.setattr(loop, "QUEUES_EVERY_NS", every)
    catalog = fakes.fake_catalog(tmp_path / "models.yaml")
    cat = load_catalog(catalog)
    worker = Worker(WorkerId("w0"), fakes.FakeRuntime(), cat.models, PPStructureV3())
    run(InProcessPool([worker]), catalog, tmp_path / "events.jsonl")
    queues = list(read_events(tmp_path / "events.jsonl", Ev.QUEUES))
    shown = [{k: q[k] for k in ("tasks", "assembling", "to_assemble")} for q in queues]
    assert len(shown) > 2
    assert any(s["tasks"]["layout"] > 0 for s in shown)  # tasks did wait
    assert all(a != b for a, b in itertools.pairwise(shown))  # only changes
    gaps = [b["ts_ns"] - a["ts_ns"] for a, b in itertools.pairwise(queues[:-1])]  # last: forced
    assert all(gap >= every for gap in gaps)
    # the last, at the end of the run: nothing waits
    assert shown[-1] == {
        "tasks": dict.fromkeys(shown[-1]["tasks"], 0),
        "assembling": 0,
        "to_assemble": 0,
    }


def test_the_queues_at_the_end_of_a_run_are_reported_however_recent_the_last(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from schedocr.node import loop

    monkeypatch.setattr(loop, "QUEUES_EVERY_NS", 10**15)  # never again after the first
    catalog = fakes.fake_catalog(tmp_path / "models.yaml")
    cat = load_catalog(catalog)
    worker = Worker(WorkerId("w0"), fakes.FakeRuntime(), cat.models, PPStructureV3())
    run(InProcessPool([worker]), catalog, tmp_path / "events.jsonl")
    _first, last = read_events(tmp_path / "events.jsonl", Ev.QUEUES)
    assert last["assembling"] == last["to_assemble"] == 0 and not any(last["tasks"].values())


def test_pages_in_assembly_are_counted_in_the_queues(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from schedocr.node import loop

    monkeypatch.setattr(loop, "QUEUES_EVERY_NS", 1)  # every change
    catalog = fakes.fake_catalog(tmp_path / "models.yaml")
    cat = load_catalog(catalog)
    worker = Worker(WorkerId("w0"), fakes.FakeRuntime(), cat.models, PPStructureV3())
    run(InProcessPool([worker]), catalog, tmp_path / "events.jsonl", jobs=2,
        assembly=LateAssembly(fakes.FakeAssembler()))  # fmt: skip
    queues = list(read_events(tmp_path / "events.jsonl", Ev.QUEUES))
    assert max(q["assembling"] for q in queues) > 0  # a page stayed in assembly a pass


class DiesRightAfterItsRestart(InProcessPool):
    """Its worker dies on its first batch; the replacement is ready and dies again in the
    same receive (a reply and a dead process seen together); the next one stays up."""

    def __init__(self, make: Callable[[], Worker]) -> None:
        super().__init__([make()])
        self.make = make
        self.died = False
        self.restarts = 0
        self.pending: list[Result] = []
        self.ready: list[tuple[WorkerId, str | None]] = []
        self.starting_now = False

    def send(self, worker: WorkerId, request: Request) -> None:
        if isinstance(request.command, Run) and not self.died:
            self.died = True
            self.pending.append(WorkerDied(worker, "killed"))
            return
        super().send(worker, request)

    def restart(self, worker: WorkerId) -> None:
        self._workers[worker] = self.make()  # a fresh process: nothing loaded
        self.restarts += 1
        self.starting_now = True
        self.ready.append((worker, None))
        if self.restarts == 1:  # ready, and dead again before the loop hears of it
            self.pending.append(WorkerDied(worker, "killed again"))

    @property
    def starting(self) -> bool:
        return self.starting_now

    def started(self) -> list[tuple[WorkerId, str | None]]:
        ready, self.ready = self.ready, []
        self.starting_now = False
        return ready

    def receive(self, timeout_ms: int) -> list[Result]:
        pending, self.pending = self.pending, []
        return pending + super().receive(timeout_ms)


def test_a_worker_dead_again_right_after_its_restart_is_restarted_again(tmp_path: Path) -> None:
    catalog = fakes.fake_catalog(tmp_path / "models.yaml")
    cat = load_catalog(catalog)
    pool = DiesRightAfterItsRestart(
        lambda: Worker(WorkerId("w0"), fakes.FakeRuntime(), cat.models, PPStructureV3())
    )
    log = tmp_path / "events.jsonl"
    finished = run(pool, catalog, log, jobs=2)
    assert len(finished) == 4 and pool.restarts == 2
    lives = [e["ev"] for e in read_events(log) if e["ev"] in (Ev.WORKER_DIED, Ev.WORKER_RESTARTED)]
    assert lives == ["worker_died", "worker_restarted", "worker_died", "worker_restarted"]


class FailsToStartOnce(InProcessPool):
    """Its worker dies on its first batch; the first replacement does not start, the
    second does."""

    def __init__(self, make: Callable[[], Worker]) -> None:
        super().__init__([make()])
        self.make = make
        self.died = False
        self.restarts = 0
        self.pending: list[Result] = []
        self.ready: list[tuple[WorkerId, str | None]] = []

    def send(self, worker: WorkerId, request: Request) -> None:
        if isinstance(request.command, Run) and not self.died:
            self.died = True
            self.pending.append(WorkerDied(worker, "killed"))
            return
        super().send(worker, request)

    def restart(self, worker: WorkerId) -> None:
        self._workers[worker] = self.make()
        self.restarts += 1
        self.ready.append((worker, "CUDA init failed" if self.restarts == 1 else None))

    @property
    def starting(self) -> bool:
        return bool(self.ready)

    def started(self) -> list[tuple[WorkerId, str | None]]:
        ready, self.ready = self.ready, []
        return ready

    def receive(self, timeout_ms: int) -> list[Result]:
        pending, self.pending = self.pending, []
        return pending + super().receive(timeout_ms)


def test_a_restart_that_fails_is_recorded_and_tried_again(tmp_path: Path) -> None:
    catalog = fakes.fake_catalog(tmp_path / "models.yaml")
    cat = load_catalog(catalog)
    pool = FailsToStartOnce(
        lambda: Worker(WorkerId("w0"), fakes.FakeRuntime(), cat.models, PPStructureV3())
    )
    log = tmp_path / "events.jsonl"
    finished = run(pool, catalog, log, jobs=2)
    assert len(finished) == 4 and pool.restarts == 2
    lives = [e for e in read_events(log) if e["ev"] in (Ev.WORKER_DIED, Ev.WORKER_RESTARTED)]
    assert [e["ev"] for e in lives] == ["worker_died", "worker_died", "worker_restarted"]
    assert lives[1]["reason"] == "did not start: CUDA init failed"


class AlwaysDies(InProcessPool):
    """Every batch kills its worker; every restart starts at once."""

    def __init__(self, make: Callable[[], Worker]) -> None:
        super().__init__([make()])
        self.make = make
        self.restarts = 0
        self.pending: list[Result] = []
        self.ready: list[tuple[WorkerId, str | None]] = []

    def send(self, worker: WorkerId, request: Request) -> None:
        if isinstance(request.command, Run):
            self.pending.append(WorkerDied(worker, "killed"))
            return
        super().send(worker, request)

    def restart(self, worker: WorkerId) -> None:
        self._workers[worker] = self.make()
        self.restarts += 1
        self.ready.append((worker, None))

    @property
    def starting(self) -> bool:
        return bool(self.ready)

    def started(self) -> list[tuple[WorkerId, str | None]]:
        ready, self.ready = self.ready, []
        return ready

    def receive(self, timeout_ms: int) -> list[Result]:
        pending, self.pending = self.pending, []
        return pending + super().receive(timeout_ms)


def test_a_node_with_no_live_worker_left_stops_even_when_idle(tmp_path: Path) -> None:
    catalog = fakes.fake_catalog(tmp_path / "models.yaml")
    cat = load_catalog(catalog)
    pool = AlwaysDies(
        lambda: Worker(WorkerId("w0"), fakes.FakeRuntime(), cat.models, PPStructureV3())
    )
    late = 10 * 10**9  # long after the first two jobs have failed
    arrivals = [
        Arrival(0, job("a", size=200)),
        Arrival(0, job("b", size=200)),
        Arrival(0, job("d", size=200)),
        Arrival(late, job("c", size=200)),
    ]
    log = tmp_path / "events.jsonl"
    with EventLog(log, "test") as events:
        ticks = itertools.count(0, 1_000_000)
        node = Node(
            fake_planner(catalog, list(pool.workers)),
            pool,
            PageImages(blank),
            InlineAssembly(fakes.FakeAssembler()),
            clock=lambda: next(ticks),
        )
        with pytest.raises(RuntimeError, match="no live worker"):
            node.serve(ScheduledJobs(arrivals), [LogSink(events)])
    # the batch of a, b and d kills it, then each of them alone: down for good after its
    # fourth death, the worker takes no new job, so the run stops before c arrives
    assert pool.restarts == 3
    arrived = [e["job"] for e in read_events(log) if e["ev"] == Ev.JOB_ARRIVED]
    assert arrived == ["a", "b", "d"]


def test_only_the_restarts_of_the_last_hour_count_against_a_worker(tmp_path: Path) -> None:
    catalog = fakes.fake_catalog(tmp_path / "models.yaml")
    cat = load_catalog(catalog)

    def restarts(apart_ns: int) -> int:
        """Of a worker that dies five times, ``apart_ns`` between two deaths."""
        pool = AlwaysDies(
            lambda: Worker(WorkerId("w0"), fakes.FakeRuntime(), cat.models, PPStructureV3())
        )
        now = 0
        node = Node(fake_planner(catalog, list(pool.workers)), pool, PageImages(blank),
                    InlineAssembly(fakes.FakeAssembler()), clock=lambda: now)  # fmt: skip
        for _ in range(5):
            node._restart(WorkerId("w0"))
            now += apart_ns
        return pool.restarts

    assert restarts(RESTART_WINDOW_NS // 10) == 3
    assert restarts(RESTART_WINDOW_NS // 3 + 1) == 5  # never more than three within an hour


def test_a_load_that_always_hangs_uses_up_the_worker_s_restarts() -> None:
    # it fails no job, so nothing else would end it: with the time a restart takes (a fifth
    # of the limit is plenty), all the restarts must fall within the window
    assert 1.2 * LOAD_TIMEOUT_S * NS_PER_S * MAX_RESTARTS < RESTART_WINDOW_NS

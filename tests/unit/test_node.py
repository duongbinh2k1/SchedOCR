"""The node loop on fake models in this process."""

from __future__ import annotations

import itertools
from collections.abc import Callable
from concurrent.futures import Future
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import fakes
from helpers import PagesSink, job
from node_support import W0, blank, fake_planner, fake_worker, run
from schedocr import timeouts
from schedocr.core.commands import Run, WorkerDied
from schedocr.core.events import Ev, Event
from schedocr.core.ids import WorkerId
from schedocr.core.jobs import Job, Page
from schedocr.core.kinds import TaskKind
from schedocr.core.units import NS_PER_S
from schedocr.eventlog import EventLog, read_events
from schedocr.node.assembly import Assembled, InlineAssembly
from schedocr.node.images import PageImages
from schedocr.node.loop import MAX_ASSEMBLY_ATTEMPTS, Node
from schedocr.node.pool import InProcessPool, News, StartFailed, WorkerStarted
from schedocr.node.sinks import LogSink
from schedocr.node.sources import NOTHING_DUE_MS, Arrival, ScheduledJobs
from schedocr.processes import ProcessDiedError
from schedocr.worker.protocol import Request
from schedocr.worker.worker import Worker
from schedocr.workflow.base import NeedsTasks, PageDocument, PageOutputs, TaskRequest


def test_the_node_runs_jobs_to_completion_and_logs_them(tmp_path: Path) -> None:
    catalog = fakes.fake_catalog(tmp_path / "models.yaml")
    worker = fake_worker(catalog)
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
    worker = fake_worker(catalog)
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
    worker = fake_worker(catalog)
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
    worker = fake_worker(catalog)
    source, assembly, sink = ResubmittedJob(), SlowFirstPage(), PagesSink()
    images = PageImages(blank)
    try:
        node = Node(fake_planner(catalog), InProcessPool([worker]), images,
                    assembly)  # fmt: skip
        node.serve(source, [Resubmits(source, assembly), sink])
    finally:
        images.close()
    assert assembly.held is not None and assembly.held.done()
    assert sorted(d.markdown for _, d in sink.pages) == ["new a-p0", "new a-p1"]


class DyingAssembly(InlineAssembly):
    """The assembly process of every page of job j1 dies."""

    def submit(self, page: PageOutputs, image: np.ndarray, final: bool) -> Future[Assembled]:
        if page.page.job_id != "j1":
            return super().submit(page, image, final)
        future: Future[Assembled] = Future()
        future.set_exception(ProcessDiedError("its assembly process died 2 times"))
        return future


def test_a_page_whose_assembly_process_dies_fails_its_job_alone(tmp_path: Path) -> None:
    catalog = fakes.fake_catalog(tmp_path / "models.yaml")
    log = tmp_path / "events.jsonl"
    finished = run(InProcessPool([fake_worker(catalog)]), catalog, log,
                   assembly=DyingAssembly(fakes.FakeAssembler()))  # fmt: skip
    assert sorted(str(p.page.job_id) for p, _ in finished) == ["j0", "j0", "j2", "j2"]
    [failed] = read_events(log, Ev.JOB_FAILED)
    assert failed["job"] == "j1"
    assert failed["reason"] == "assembly of j1-p0: its assembly process died 2 times"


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
    monkeypatch.setattr(timeouts, "STALL_S", 0.05)  # a lost page: fail fast
    catalog = fakes.fake_catalog(tmp_path / "models.yaml")
    worker = fake_worker(catalog)
    finished = run(InProcessPool([worker]), catalog, tmp_path / "events.jsonl", jobs=2,
                   assembly=LateAssembly(fakes.FakeAssembler()))  # fmt: skip
    assert len(finished) == 4


class NeverAnswers(InProcessPool):
    def receive(self, timeout_ms: int) -> list[News]:
        return []


def test_a_run_that_stops_progressing_ends_with_an_error(tmp_path: Path) -> None:
    catalog = fakes.fake_catalog(tmp_path / "models.yaml")
    ticks = itertools.count(0, timeouts.STALL_S * NS_PER_S // 100)
    node = Node(fake_planner(catalog), NeverAnswers([fake_worker(catalog)]), PageImages(blank),
                InlineAssembly(fakes.FakeAssembler()), clock=lambda: next(ticks))  # fmt: skip
    # its one batch never answers: the limit while a batch runs applies, not the idle one
    with pytest.raises(RuntimeError, match="no progress for 1800 s"):
        node.serve(ScheduledJobs([Arrival(0, job("j0", pages=1, size=200))]))


class NeverFinishes(InlineAssembly):
    def submit(self, page: PageOutputs, image: np.ndarray, final: bool) -> Future[Assembled]:
        return Future()


def test_with_no_batch_running_the_shorter_stall_limit_applies(tmp_path: Path) -> None:
    catalog = fakes.fake_catalog(tmp_path / "models.yaml")
    ticks = itertools.count(0, timeouts.STALL_S * NS_PER_S // 100)
    node = Node(fake_planner(catalog), InProcessPool([fake_worker(catalog)]), PageImages(blank),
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
    worker = fake_worker(catalog)
    assembler = AsksUntilTheLast()
    finished = run(InProcessPool([worker]), catalog, tmp_path / "events.jsonl", jobs=1,
                   assembly=InlineAssembly(assembler))  # fmt: skip
    assert [d.markdown for _, d in finished] == ["done", "done"]
    assert sorted(assembler.finals) == sorted(([False] * (MAX_ASSEMBLY_ATTEMPTS - 1) + [True]) * 2)


@pytest.mark.parametrize("bad", ["j1-p0", "j1-p1"])  # the first page: its sibling too
def test_an_unreadable_page_fails_its_job_and_the_run_goes_on(tmp_path: Path, bad: str) -> None:
    catalog = fakes.fake_catalog(tmp_path / "models.yaml")
    worker = fake_worker(catalog)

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
    worker = fake_worker(catalog)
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
    worker = fake_worker(catalog)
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
    worker = fake_worker(catalog)
    run(InProcessPool([worker]), catalog, tmp_path / "events.jsonl")
    _first, last = read_events(tmp_path / "events.jsonl", Ev.QUEUES)
    assert last["assembling"] == last["to_assemble"] == 0 and not any(last["tasks"].values())


class FinishesLater(Future[Assembled]):
    """Waits for a process at the first looks, is assembled at the next ones, then done."""

    def __init__(self, result: Assembled) -> None:
        super().__init__()
        self.result_ = result
        self.looks = 0

    def done(self) -> bool:
        self.looks += 1
        if self.looks == 4:
            self.set_running_or_notify_cancel()
        if self.looks == 8:
            self.set_result(self.result_)
        return super().done()


class SlowAssembly(InlineAssembly):
    def submit(self, page: PageOutputs, image: np.ndarray, final: bool) -> Future[Assembled]:
        return FinishesLater(super().submit(page, image, final).result())


def test_pages_in_assembly_and_waiting_for_it_are_counted_in_the_queues(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from schedocr.node import loop

    monkeypatch.setattr(loop, "QUEUES_EVERY_NS", 1)  # every change
    catalog = fakes.fake_catalog(tmp_path / "models.yaml")
    worker = fake_worker(catalog)
    run(InProcessPool([worker]), catalog, tmp_path / "events.jsonl", jobs=2,
        assembly=SlowAssembly(fakes.FakeAssembler()))  # fmt: skip
    queues = list(read_events(tmp_path / "events.jsonl", Ev.QUEUES))
    seen = [(q["assembling"], q["to_assemble"]) for q in queues]
    assert seen.index((0, 2)) < seen.index((2, 0))  # both pages wait, then are assembled


class Restarted(InProcessPool):
    """One worker that dies under the batches numbered in ``deaths``; each restart gives the
    next of ``starts`` (None: ready; else why it could not start), then all succeed."""

    def __init__(
        self,
        make: Callable[[], Worker],
        deaths: Callable[[int], bool] = lambda n: n == 1,
        starts: tuple[str | None, ...] = (),
        dies_at_once: bool = False,
    ) -> None:
        super().__init__([make()])
        self.make, self.deaths, self.starts = make, deaths, list(starts)
        self.dies_at_once = dies_at_once
        self.batches = self.restarts = 0

    def send(self, worker: WorkerId, request: Request) -> None:
        if isinstance(request.command, Run):
            self.batches += 1
            if self.deaths(self.batches):
                self._news.append(WorkerDied(worker, "killed"))
                return
        super().send(worker, request)

    def restart(self, worker: WorkerId) -> None:
        self.restarts += 1
        self._workers[worker] = self.make()  # a fresh process: nothing loaded
        failure = self.starts.pop(0) if self.starts else None
        self._news.append(StartFailed(worker, failure) if failure else WorkerStarted(worker))
        if self.dies_at_once and self.restarts == 1:  # ready, and dead before the loop hears
            self._news.append(WorkerDied(worker, "killed again"))

    @property
    def starting(self) -> bool:
        return any(isinstance(n, (StartFailed, WorkerStarted)) for n in self._news)


def _lives(log: Path) -> list[dict[str, Any]]:
    return [e for e in read_events(log) if e["ev"] in (Ev.WORKER_DIED, Ev.WORKER_RESTARTED)]


def test_a_worker_dead_again_right_after_its_restart_is_restarted_again(tmp_path: Path) -> None:
    catalog = fakes.fake_catalog(tmp_path / "models.yaml")
    pool = Restarted(lambda: fake_worker(catalog), dies_at_once=True)
    log = tmp_path / "events.jsonl"
    finished = run(pool, catalog, log, jobs=2)
    assert len(finished) == 4 and pool.restarts == 2
    lives = [e["ev"] for e in _lives(log)]
    assert lives == ["worker_died", "worker_restarted", "worker_died", "worker_restarted"]


def test_a_restart_that_fails_is_recorded_and_tried_again(tmp_path: Path) -> None:
    catalog = fakes.fake_catalog(tmp_path / "models.yaml")
    pool = Restarted(lambda: fake_worker(catalog), starts=("CUDA init failed",))
    log = tmp_path / "events.jsonl"
    finished = run(pool, catalog, log, jobs=2)
    assert len(finished) == 4 and pool.restarts == 2
    lives = _lives(log)
    assert [e["ev"] for e in lives] == ["worker_died", "worker_died", "worker_restarted"]
    assert lives[1]["reason"] == "did not start: CUDA init failed"


def test_a_node_with_no_live_worker_left_stops_even_when_idle(tmp_path: Path) -> None:
    catalog = fakes.fake_catalog(tmp_path / "models.yaml")
    pool = Restarted(lambda: fake_worker(catalog), deaths=lambda n: True)
    late = 10 * NS_PER_S  # long after the first jobs have failed
    arrivals = [*(Arrival(0, job(j, size=200)) for j in "abd"), Arrival(late, job("c", size=200))]
    log = tmp_path / "events.jsonl"
    with EventLog(log, "test") as events:
        ticks = itertools.count(0, 1_000_000)
        node = Node(fake_planner(catalog), pool, PageImages(blank),
                    InlineAssembly(fakes.FakeAssembler()), clock=lambda: next(ticks))  # fmt: skip
        with pytest.raises(RuntimeError, match="no live worker"):
            node.serve(ScheduledJobs(arrivals), [LogSink(events)])
    # the batch of a, b and d kills it, then each of them alone: down for good after its
    # fourth death, the worker takes no new job, so the run stops before c arrives
    assert pool.restarts == 3
    arrived = [e["job"] for e in read_events(log) if e["ev"] == Ev.JOB_ARRIVED]
    assert arrived == ["a", "b", "d"]


def test_only_the_restarts_of_the_last_hour_count_against_a_worker(tmp_path: Path) -> None:
    catalog = fakes.fake_catalog(tmp_path / "models.yaml")

    def restarts(apart_s: int) -> int:
        """Of a worker that dies five times, ``apart_s`` between two deaths."""
        pool = Restarted(lambda: fake_worker(catalog))
        now = 0
        node = Node(fake_planner(catalog), pool, PageImages(blank),
                    InlineAssembly(fakes.FakeAssembler()), clock=lambda: now)  # fmt: skip
        for _ in range(5):
            node._restart(W0)
            now += apart_s * NS_PER_S
        return pool.restarts

    assert restarts(timeouts.RESTART_WINDOW_S // 10) == 3
    assert restarts(timeouts.RESTART_WINDOW_S // 3 + 1) == 5  # never over three within an hour

"""The node loop: the only place with I/O around the planner (02-architecture §2.2).

It takes jobs from its source when they are due (and starts decoding their pages), sends
the planner's commands to the workers (with the page images each worker still lacks), feeds
replies back with their arrival time, has ready pages assembled off the loop, and hands every
event and finished page to its sinks. A page is done when its assembly returns a document;
if assembly asks for more tasks, the planner schedules them and the page is assembled again
(at most ``MAX_ASSEMBLY_ATTEMPTS`` times; the last attempt must finish with what it has).
"""

from __future__ import annotations

import time
from collections.abc import Iterable, Sequence
from concurrent.futures import Future
from dataclasses import dataclass, field

from schedocr import timeouts
from schedocr.core.commands import Command, Run, WorkerDied
from schedocr.core.contracts import Image
from schedocr.core.events import Ev, Event
from schedocr.core.ids import JobId, PageId, WorkerId
from schedocr.core.jobs import Job, Page
from schedocr.core.units import NS_PER_S, Clock
from schedocr.node.assembly import Assembled, Assembly
from schedocr.node.images import PageImages
from schedocr.node.pool import News, StartFailed, WorkerPool, WorkerStarted
from schedocr.node.sinks import NodeSink
from schedocr.node.sources import JobSource
from schedocr.planner.planner import Planner
from schedocr.processes import ProcessDiedError
from schedocr.worker.protocol import Request
from schedocr.workflow.base import NeedsTasks, PageOutputs

# How long the loop waits for replies when nothing else is due.
IDLE_WAIT_MS = 50
# While pages are being assembled, the loop looks at them this often.
ASSEMBLY_POLL_MS = 5
MAX_ASSEMBLY_ATTEMPTS = 3
# Queue lengths are reported (a ``queues`` event) when they change, at most this often.
QUEUES_EVERY_NS = NS_PER_S


@dataclass(slots=True)
class _Shipping:
    """Which pages each worker holds, and which it should drop with its next request."""

    held: dict[WorkerId, set[PageId]] = field(default_factory=dict)
    to_drop: dict[WorkerId, list[PageId]] = field(default_factory=dict)

    def missing(self, worker: WorkerId, pages: Iterable[PageId]) -> list[PageId]:
        held = self.held.get(worker, set())
        return [p for p in dict.fromkeys(pages) if p not in held]

    def shipped(self, worker: WorkerId, pages: Iterable[PageId]) -> None:
        self.held.setdefault(worker, set()).update(pages)

    def finished(self, page_id: PageId) -> None:
        for worker, held in self.held.items():
            if page_id in held:
                held.discard(page_id)
                self.to_drop.setdefault(worker, []).append(page_id)

    def drops(self, worker: WorkerId) -> tuple[PageId, ...]:
        return tuple(self.to_drop.pop(worker, ()))

    def lost(self, worker: WorkerId) -> None:
        """The worker's process is gone, and the pages it held with it."""
        self.held.pop(worker, None)
        self.to_drop.pop(worker, None)


@dataclass(slots=True)
class _Assembling:
    page: PageOutputs
    attempt: int
    future: Future[Assembled]


class Node:
    def __init__(
        self,
        planner: Planner,
        pool: WorkerPool,
        images: PageImages,
        assembly: Assembly,
        clock: Clock = time.monotonic_ns,
    ) -> None:
        self._planner = planner
        self._pool = pool
        self._images = images
        self._assembly = assembly
        self._sinks: list[NodeSink] = []
        self._clock = clock
        self._shipping = _Shipping()
        self._pages: dict[PageId, Page] = {}
        self._attempts: dict[PageId, int] = {}
        self._assembling: list[_Assembling] = []
        self._queues: dict[str, object] = {}  # last reported (QUEUES)
        self._queues_at = -QUEUES_EVERY_NS
        self._start = 0
        self._restarts: dict[WorkerId, list[int]] = {}  # when each worker was restarted
        self._progress_ns = 0  # when something last happened

    def serve(
        self, source: JobSource, sinks: Sequence[NodeSink] = (), start_ns: int | None = None
    ) -> None:
        """Until the source is finished and every job it gave has ended (or failed); events
        and finished pages go to ``sinks``.

        Times are from ``start_ns`` on the node's clock (default: now); a source that stamps
        jobs itself must use the same origin."""
        self._sinks = list(sinks)
        self._start = self._clock() if start_ns is None else start_ns
        self._record(Event(Ev.RUN_START, 0))
        # a worker still warming up after a restart is waited for: it then ends cleanly
        while not source.finished or not self._planner.idle or self._pool.starting:
            now = self._now()
            for job in source.poll(now):
                self._submit(job, now)
                self._progress_ns = now
            for command in self._planner.step(now):
                self._send(command)
                self._progress_ns = now
            self._flush()
            self._collect_assembled()
            self._report_queues(now)
            # also when idle: a server would otherwise take jobs it can never run
            if not self._planner.can_progress and not self._pool.starting:
                self._flush()
                raise RuntimeError("no live worker left")
            # a worker that is running a command, or warming up after a restart, may be
            # silent for minutes
            busy = self._planner.running or self._pool.starting
            limit_s = timeouts.BUSY_STALL_S if busy else timeouts.STALL_S
            if not self._planner.idle and now - self._progress_ns > limit_s * NS_PER_S:
                self._flush()
                state = self._planner.describe()
                self._record(Event(Ev.STALLED, now, {"state": state}))
                raise RuntimeError(f"no progress for {limit_s} s: {state}")
            for news in self._pool.receive(self._wait_ms(source, now)):
                self._heard(news)
        self._flush()
        self._report_queues(self._now(), force=True)
        self._record(Event(Ev.RUN_END, self._now()))

    def _heard(self, news: News) -> None:
        now = self._now()
        self._progress_ns = now
        match news:
            case WorkerStarted():
                self._planner.worker_restarted(news.worker, now)
            case StartFailed():
                # still dead to the planner; seen in the event log and the metrics, and tried
                # again while the worker has restarts left
                reason = f"did not start: {news.reason}"
                self._record(Event(Ev.WORKER_DIED, now, {"worker": news.worker, "reason": reason}))
                self._restart(news.worker)
            case WorkerDied():
                self._planner.on_result(news, now)
                self._restart(news.worker)  # the others go on while it warms up
            case _:
                self._planner.on_result(news, now)

    def _restart(self, worker: WorkerId) -> None:
        self._shipping.lost(worker)
        now, window = self._now(), timeouts.RESTART_WINDOW_S * NS_PER_S
        recent = [t for t in self._restarts.get(worker, []) if now - t < window]
        if len(recent) >= timeouts.MAX_RESTARTS:
            return  # it keeps dying: left down (a server stays up on its other workers)
        self._restarts[worker] = [*recent, now]
        self._pool.restart(worker)

    def _wait_ms(self, source: JobSource, now: int) -> int:
        wait = min(IDLE_WAIT_MS, source.wait_ms(now))
        if self._assembling:
            wait = min(wait, ASSEMBLY_POLL_MS)
        return wait

    def _submit(self, job: Job, now: int) -> None:
        self._planner.submit(job, now)
        for page in job.pages:
            self._pages[page.page_id] = page
            self._images.prefetch(page)

    def _send(self, command: Command) -> None:
        worker = command.worker
        put = {}
        if isinstance(command, Run):
            for page_id in self._shipping.missing(worker, (t.page_id for t in command.tasks)):
                if page_id not in self._pages:
                    continue  # its job failed earlier in this pass
                image = self._image(self._pages[page_id])
                if image is not None:
                    put[page_id] = image
            # a page that could not be read failed its job: its tasks are not sent
            tasks = tuple(t for t in command.tasks if t.page_id in self._pages)
            if not tasks:
                self._planner.command_dropped(worker)
                return
            if len(tasks) < len(command.tasks):
                command = Run(worker, command.model, tasks)
            # a page read before a sibling failed its job is not sent either
            put = {p: image for p, image in put.items() if p in self._pages}
            self._shipping.shipped(worker, put)
        self._pool.send(worker, Request(command, put, self._shipping.drops(worker)))

    def _image(self, page: Page) -> Image | None:
        """The page's image; None if it cannot be read, and then its job has failed."""
        try:
            return self._images.get(page)
        except Exception as e:
            self._fail(page.job_id, f"cannot read {page.page_id}: {e!r}")
            return None

    def _fail(self, job_id: JobId, reason: str) -> None:
        self._planner.fail_job(job_id, reason, self._now())
        # at once: other pages of the job handled in the same pass must see it is gone
        self._forget_job_pages(job_id)

    def _flush(self) -> None:
        for event in self._planner.take_events():
            self._record(event)
            if event.ev is Ev.JOB_FAILED:
                self._forget_job_pages(JobId(event.fields["job"]))
        for page in self._planner.take_ready():
            if not self._live(page.page):
                continue  # its job failed
            attempt = self._attempts.get(page.page.page_id, 0) + 1
            self._attempts[page.page.page_id] = attempt
            image = self._image(page.page)
            if image is None:
                continue  # and with it its job
            future = self._assembly.submit(page, image, final=attempt >= MAX_ASSEMBLY_ATTEMPTS)
            self._assembling.append(_Assembling(page, attempt, future))

    def _collect_assembled(self) -> None:
        done: list[_Assembling] = []
        still: list[_Assembling] = []
        for item in self._assembling:  # one look per future: it may finish meanwhile
            (done if item.future.done() else still).append(item)
        self._assembling = still
        for item in done:
            self._assembled(item)
        self._flush()

    def _assembled(self, item: _Assembling) -> None:
        page = item.page.page
        now = self._now()
        self._progress_ns = now  # also for a failed job's: others waited for its process
        if not self._live(page):
            return  # its job failed meanwhile
        try:
            done = item.future.result()
        except Exception as e:
            why = str(e) if isinstance(e, ProcessDiedError) else repr(e)
            self._fail(page.job_id, f"assembly of {page.page_id}: {why}")
            return
        more = len(done.result.requests) if isinstance(done.result, NeedsTasks) else 0
        self._record(
            Event(
                Ev.ASSEMBLY,
                now,
                {
                    "page": page.page_id,
                    "attempt": item.attempt,
                    "time_ns": done.time_ns,
                    "more_tasks": more,
                },
            )
        )
        if isinstance(done.result, NeedsTasks):
            try:
                self._planner.extend_page(page.page_id, done.result.requests)
            except ValueError as e:  # the assembler asked for tasks the workflow cannot run
                self._fail(page.job_id, f"assembly of {page.page_id}: {e}")
            return
        self._planner.complete_page(page.page_id, now)
        self._release(page.page_id)
        for sink in self._sinks:
            sink.on_page(item.page, done.result)

    def _live(self, page: Page) -> bool:
        """The page belongs to a job still in the run (a job id is used once in a run)."""
        return page.page_id in self._pages

    def _forget_job_pages(self, job_id: JobId) -> None:
        # those that wait for a process would keep others from it
        self._assembling = [
            a for a in self._assembling if a.page.page.job_id != job_id or not a.future.cancel()
        ]
        for page_id in [p for p, page in self._pages.items() if page.job_id == job_id]:
            self._release(page_id)

    def _release(self, page_id: PageId) -> None:
        self._pages.pop(page_id, None)
        self._attempts.pop(page_id, None)
        self._images.release(page_id)
        self._shipping.finished(page_id)

    def _report_queues(self, now: int, *, force: bool = False) -> None:
        """What waits where: tasks per kind for the GPU, pages being assembled and pages that
        wait for a free assembly process. Only when it changed, and at most once per
        ``QUEUES_EVERY_NS``."""
        if not force and now - self._queues_at < QUEUES_EVERY_NS:
            return
        taken = sum(a.future.running() or a.future.done() for a in self._assembling)
        queues = {
            "tasks": {str(k): n for k, n in self._planner.queued().items()},
            "assembling": taken,
            "to_assemble": len(self._assembling) - taken,
        }
        if queues == self._queues:
            return
        self._queues_at, self._queues = now, queues
        self._record(Event(Ev.QUEUES, now, queues))

    def _record(self, event: Event) -> None:
        for sink in self._sinks:
            sink.on_event(event)

    def _now(self) -> int:
        return self._clock() - self._start

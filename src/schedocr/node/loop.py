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

from schedocr.core.commands import Command, Run, WorkerDied
from schedocr.core.contracts import Image
from schedocr.core.events import Ev, Event
from schedocr.core.ids import JobId, PageId, WorkerId
from schedocr.core.jobs import Job, Page
from schedocr.core.units import NS_PER_S, Clock
from schedocr.node.assembly import Assembled, Assembly, crashed
from schedocr.node.images import PageImages
from schedocr.node.pool import WorkerPool
from schedocr.node.sinks import NodeSink
from schedocr.node.sources import JobSource
from schedocr.planner.planner import Planner
from schedocr.worker.protocol import Request
from schedocr.workflow.base import NeedsTasks, PageOutputs

# How long the loop waits for replies when nothing else is due.
IDLE_WAIT_MS = 50
# While pages are being assembled, the loop looks at them this often.
ASSEMBLY_POLL_MS = 5
MAX_ASSEMBLY_ATTEMPTS = 3
# A worker that dies is replaced at most this many times (02-architecture §2.5).
MAX_RESTARTS = 3  # per worker, within any RESTART_WINDOW_NS
RESTART_WINDOW_NS = 3600 * NS_PER_S
# Work pending and nothing happening this long: the run stops with an error, not a hang.
STALL_NS = 300_000_000_000
# The same while a worker runs a command, which may take minutes; one that hangs ends its
# process before that (worker/process.py), so this is for a process that cannot even end.
RUN_STALL_NS = 1_800_000_000_000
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
    alone: bool = False  # its process died once: nothing else is assembled meanwhile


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
        # pages whose assembly process died once: assembled again alone, and a second
        # death fails their job
        self._assembly_crashed: set[PageId] = set()
        self._to_assemble: list[tuple[PageOutputs, int]] = []  # ready, with their attempt
        self._suspects: list[tuple[PageOutputs, int]] = []  # to assemble again, one by one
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
            limit = RUN_STALL_NS if busy else STALL_NS
            if not self._planner.idle and now - self._progress_ns > limit:
                self._flush()
                state = self._planner.describe()
                self._record(Event(Ev.STALLED, now, {"state": state}))
                raise RuntimeError(f"no progress for {limit // 10**9} s: {state}")
            results = self._pool.receive(self._wait_ms(source, now))
            # restarts first: a worker that died again right after its start is then dead
            # to the planner as well, and restarted again
            for worker, failure in self._pool.started():
                if failure is None:
                    self._planner.worker_restarted(worker, self._now())
                else:
                    # still dead to the planner; seen in the event log and the metrics, and
                    # tried again while the worker has restarts left
                    reason = f"did not start: {failure}"
                    self._record(
                        Event(Ev.WORKER_DIED, self._now(), {"worker": worker, "reason": reason})
                    )
                    self._restart(worker)
                self._progress_ns = self._now()
            for result in results:
                self._planner.on_result(result, self._now())
                if isinstance(result, WorkerDied):
                    self._restart(result.worker)  # the others go on while it warms up
                self._progress_ns = self._now()
        self._flush()
        self._report_queues(self._now(), force=True)
        self._record(Event(Ev.RUN_END, self._now()))

    def _restart(self, worker: WorkerId) -> None:
        self._shipping.lost(worker)
        now = self._now()
        recent = [t for t in self._restarts.get(worker, []) if now - t < RESTART_WINDOW_NS]
        if len(recent) >= MAX_RESTARTS:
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
            self._to_assemble.append((page, attempt))
        self._start_assemblies()

    def _start_assemblies(self) -> None:
        """Hand ready pages to assembly. A page whose process died is assembled again alone,
        once the others in flight have finished, and nothing else starts until it is done:
        if it kills its process again, no other page dies with it (as for workers, §2.5)."""
        if any(item.alone for item in self._assembling):
            return
        while self._suspects and not self._assembling:
            self._start_assembly(*self._suspects.pop(0), alone=True)
        if self._suspects or any(item.alone for item in self._assembling):
            return
        ready, self._to_assemble = self._to_assemble, []
        for page, attempt in ready:
            self._start_assembly(page, attempt, alone=False)

    def _start_assembly(self, page: PageOutputs, attempt: int, *, alone: bool) -> None:
        if not self._live(page.page):
            return  # its job failed while the page waited
        image = self._image(page.page)
        if image is None:
            return
        future = self._assembly.submit(page, image, final=attempt >= MAX_ASSEMBLY_ATTEMPTS)
        self._assembling.append(_Assembling(page, attempt, future, alone))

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
        self._progress_ns = now
        if not self._live(page):
            return  # its job failed meanwhile (its id may have come back with a new job)
        try:
            done = item.future.result()
        except Exception as e:
            if crashed(e) and page.page_id not in self._assembly_crashed:
                # its process died, maybe over another page: once more, alone
                self._assembly_crashed.add(page.page_id)
                self._suspects.append((item.page, item.attempt))
                return
            # a crash says nothing of its cause here: the process's last words are in the log
            why = "its process died twice (see the server log)" if crashed(e) else repr(e)
            self._fail(page.job_id, f"assembly of {page.page_id}: {why}")
            return
        if item.alone:  # assembled alone without killing its process: cleared
            self._assembly_crashed.discard(page.page_id)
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
        """The page belongs to a job still in the run: the same object, not just the same id,
        since a client may submit a failed job's id again while its assembly is under way."""
        return self._pages.get(page.page_id) is page

    def _forget_job_pages(self, job_id: JobId) -> None:
        for page_id in [p for p, page in self._pages.items() if page.job_id == job_id]:
            self._release(page_id)

    def _release(self, page_id: PageId) -> None:
        self._pages.pop(page_id, None)
        self._attempts.pop(page_id, None)
        self._assembly_crashed.discard(page_id)
        self._images.release(page_id)
        self._shipping.finished(page_id)

    def _report_queues(self, now: int, *, force: bool = False) -> None:
        """What waits where: tasks per kind for the GPU; pages handed to assembly (being
        assembled, or queued for a free process) and pages held back from it (one assembled
        alone after its process died). Only when it changed, and at most once per
        ``QUEUES_EVERY_NS``."""
        if not force and now - self._queues_at < QUEUES_EVERY_NS:
            return
        queues = {
            "tasks": {str(k): n for k, n in self._planner.queued().items()},
            "assembling": len(self._assembling),
            "to_assemble": len(self._to_assemble) + len(self._suspects),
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

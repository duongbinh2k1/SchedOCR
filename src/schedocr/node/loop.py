"""The node loop: the only place with I/O around the planner (02-architecture §2.2).

It submits jobs when they arrive, sends the planner's commands to the workers (with the page
images each worker still lacks), feeds replies back with their arrival time, hands finished
pages on, and writes every planner event to the log.
"""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

from schedocr.core.commands import Command, Run
from schedocr.core.contracts import Image
from schedocr.core.events import Ev, Event
from schedocr.core.ids import JobId, PageId, WorkerId
from schedocr.core.jobs import Job, Page
from schedocr.eventlog import EventLog
from schedocr.node.pool import WorkerPool
from schedocr.planner.planner import FinishedPage, Planner
from schedocr.worker.protocol import Request

Clock = Callable[[], int]
# How long the loop waits for replies when nothing else is due.
IDLE_WAIT_MS = 50


@dataclass(frozen=True, slots=True)
class Arrival:
    at_ns: int  # since the start of the run
    job: Job


class PageImages:
    """Page images for the run, read once per page and held until the page is finished."""

    def __init__(self, read: Callable[[Page], Image]) -> None:
        self._read = read
        self._images: dict[PageId, Image] = {}

    def get(self, page: Page) -> Image:
        image = self._images.get(page.page_id)
        if image is None:
            image = self._images[page.page_id] = self._read(page)
        return image

    def release(self, page_id: PageId) -> None:
        self._images.pop(page_id, None)


@dataclass(slots=True)
class _Shipping:
    """Which pages each worker holds, and which it should drop with its next request."""

    held: dict[WorkerId, set[PageId]] = field(default_factory=dict)
    to_drop: dict[WorkerId, list[PageId]] = field(default_factory=dict)

    def missing(self, worker: WorkerId, pages: Iterable[PageId]) -> list[PageId]:
        held = self.held.setdefault(worker, set())
        new = [p for p in dict.fromkeys(pages) if p not in held]
        held.update(new)
        return new

    def finished(self, page_id: PageId) -> None:
        for worker, held in self.held.items():
            if page_id in held:
                held.discard(page_id)
                self.to_drop.setdefault(worker, []).append(page_id)

    def drops(self, worker: WorkerId) -> tuple[PageId, ...]:
        return tuple(self.to_drop.pop(worker, ()))


class Node:
    def __init__(
        self,
        planner: Planner,
        pool: WorkerPool,
        images: PageImages,
        on_page: Callable[[FinishedPage], None],
        log: EventLog | None = None,
        clock: Clock = time.monotonic_ns,
    ) -> None:
        self._planner = planner
        self._pool = pool
        self._images = images
        self._on_page = on_page
        self._log = log
        self._clock = clock
        self._shipping = _Shipping()
        self._pages: dict[PageId, Page] = {}
        self._start = 0

    def run(self, arrivals: Iterable[Arrival]) -> None:
        """Until every job has arrived and finished (or failed)."""
        pending = deque(sorted(arrivals, key=lambda a: a.at_ns))
        self._start = self._clock()
        self._record(Event(Ev.RUN_START, 0, {"jobs": len(pending)}))
        while pending or not self._planner.idle:
            now = self._now()
            while pending and pending[0].at_ns <= now:
                self._submit(pending.popleft().job, now)
            for command in self._planner.step(now):
                self._send(command)
            self._flush()
            if not self._planner.idle and not self._planner.can_progress:
                raise RuntimeError("no live worker can run the remaining work")
            wait = IDLE_WAIT_MS if not pending else max(0, (pending[0].at_ns - now) // 1_000_000)
            for result in self._pool.receive(min(wait, IDLE_WAIT_MS)):
                self._planner.on_result(result, self._now())
        self._flush()
        self._record(Event(Ev.RUN_END, self._now()))

    def _submit(self, job: Job, now: int) -> None:
        for page in job.pages:
            self._pages[page.page_id] = page
        self._planner.submit(job, now)

    def _send(self, command: Command) -> None:
        worker = command.worker
        put = {}
        if isinstance(command, Run):
            for page_id in self._shipping.missing(worker, (t.page_id for t in command.tasks)):
                put[page_id] = self._images.get(self._pages[page_id])
        self._pool.send(worker, Request(command, put, self._shipping.drops(worker)))

    def _flush(self) -> None:
        for event in self._planner.take_events():
            self._record(event)
            if event.ev is Ev.JOB_FAILED:
                self._forget_job_pages(JobId(event.fields["job"]))
        for page in self._planner.take_finished():
            self._release(page.page.page_id)
            self._on_page(page)

    def _forget_job_pages(self, job_id: JobId) -> None:
        for page_id in [p for p, page in self._pages.items() if page.job_id == job_id]:
            self._release(page_id)

    def _release(self, page_id: PageId) -> None:
        self._pages.pop(page_id, None)
        self._images.release(page_id)
        self._shipping.finished(page_id)

    def _record(self, event: Event) -> None:
        if self._log is not None:
            self._log.write(event)

    def _now(self) -> int:
        return self._clock() - self._start

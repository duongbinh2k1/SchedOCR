"""The accepted jobs, on their way to the node loop (``QueuedJobs``) and as clients see them
(``JobStore``). The HTTP threads and the node's thread share both."""

from __future__ import annotations

import threading
import time
from collections import Counter, deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from enum import StrEnum
from itertools import islice
from typing import Any

from schedocr.core.events import Ev, Event
from schedocr.core.jobs import Job
from schedocr.workflow.base import PageDocument, PageOutputs

QUEUE_POLL_MS = 5  # the longest a job waits for an idle node loop


class ShuttingDownError(RuntimeError):
    pass


class QueuedJobs:
    """A job source for the node; finished once closed and drained."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: deque[Job] = deque()
        self._closed = False

    def put(self, job: Job) -> None:
        with self._lock:
            if self._closed:
                raise ShuttingDownError("the server is shutting down")
            self._jobs.append(job)

    @property
    def closed(self) -> bool:
        with self._lock:
            return self._closed

    def close(self) -> None:
        """No more jobs: the node finishes those it has, then stops."""
        with self._lock:
            self._closed = True

    @property
    def finished(self) -> bool:
        with self._lock:
            return self._closed and not self._jobs

    def poll(self, now_ns: int) -> list[Job]:
        with self._lock:
            jobs = list(self._jobs)
            self._jobs.clear()
        return jobs

    def wait_ms(self, now_ns: int) -> int:
        return QUEUE_POLL_MS


class State(StrEnum):
    QUEUED = "queued"  # accepted, not yet with the planner
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"


@dataclass(frozen=True, slots=True)
class JobRecord:
    """A snapshot of a job."""

    job: str
    files: tuple[str, ...]  # the client's names
    sizes: tuple[tuple[int, int], ...]  # width and height of each page
    arrival_ns: int
    deadline_ns: int
    submitted: float  # wall clock, Unix time
    state: State = State.QUEUED
    pages_done: int = 0
    latency_ns: int | None = None
    on_time: bool | None = None
    reason: str | None = None  # why it failed

    @property
    def ended(self) -> bool:
        return self.state in (State.DONE, State.FAILED)


class JobStore:
    """A node sink: the state of each accepted job and, once done, its documents. An ended job is
    kept until a client forgets it or more than ``keep_ended`` have ended, oldest first;
    ``on_drop`` is called for each that goes."""

    def __init__(
        self, keep_ended: int = 10_000, on_drop: Callable[[str], None] = lambda job_id: None
    ) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, JobRecord] = {}  # in the order they were accepted
        self._documents: dict[str, dict[int, PageDocument]] = {}  # by page index
        self._ended: dict[str, None] = {}  # in the order they ended
        self._unclaimed: set[str] = set()  # ended, but nobody asked for its result or saw it failed
        self._keep_ended = keep_ended
        self._on_drop = on_drop

    def add(self, job: Job, files: Sequence[str] = ()) -> None:
        """Add an accepted job; its id must be new."""
        record = JobRecord(
            job.job_id,
            tuple(files),
            tuple((p.width, p.height) for p in job.pages),
            job.arrival_ns,
            job.deadline_ns,
            time.time(),
        )
        with self._lock:
            self._jobs[job.job_id] = record
            self._documents[job.job_id] = {}

    def discard(self, job_id: str) -> None:
        """Drop a job that was never queued, if it was recorded."""
        with self._lock:
            self._drop(job_id)

    def get(self, job_id: str) -> JobRecord | None:
        with self._lock:
            record = self._jobs.get(job_id)
            if record is not None:
                self._told(record)
            return record

    def latest(self, n: int) -> list[JobRecord]:
        """The last ``n`` jobs accepted, newest first."""
        with self._lock:
            records = list(islice(reversed(self._jobs.values()), n))
            for record in records:
                self._told(record)
            return records

    def _told(self, record: JobRecord) -> None:
        if record.state is State.FAILED:  # its state is all there is to fetch
            self._unclaimed.discard(record.job)

    def result(self, job_id: str) -> tuple[JobRecord, Mapping[int, PageDocument]] | None:
        """The job and, once it is done, its documents by page index; None if unknown."""
        with self._lock:
            record = self._jobs.get(job_id)
            if record is None:
                return None
            self._unclaimed.discard(job_id)
            done = record.state is State.DONE
            return record, dict(self._documents[job_id]) if done else {}

    def forget(self, job_id: str) -> bool | None:
        """Drop an ended job. False if it has not ended, None if unknown."""
        with self._lock:
            record = self._jobs.get(job_id)
            if record is None:
                return None
            if not record.ended:
                return False
            self._drop(job_id)
        self._on_drop(job_id)
        return True

    def unclaimed(self) -> int:
        with self._lock:
            return len(self._unclaimed)

    def counts(self) -> dict[State, int]:
        with self._lock:
            counted = Counter(r.state for r in self._jobs.values())
        return {state: counted[state] for state in State}

    def _drop(self, job_id: str) -> None:
        self._jobs.pop(job_id, None)
        self._documents.pop(job_id, None)
        self._ended.pop(job_id, None)
        self._unclaimed.discard(job_id)

    def on_event(self, event: Event) -> None:
        f = event.fields
        gone: list[str] = []
        with self._lock:
            match event.ev:
                case Ev.JOB_ARRIVED:
                    self._change(f["job"], state=State.RUNNING)
                case Ev.PAGE_DONE:
                    self._change(f["job"], pages_done=self._jobs[f["job"]].pages_done + 1)
                case Ev.JOB_DONE:
                    self._change(
                        f["job"],
                        state=State.DONE,
                        latency_ns=f["latency_ns"],
                        on_time=f["on_time"],
                    )
                    gone = self._ended_now(f["job"])
                case Ev.JOB_FAILED:
                    self._change(
                        f["job"],
                        state=State.FAILED,
                        latency_ns=f["latency_ns"],
                        on_time=False,
                        reason=f["reason"],
                    )
                    self._documents[f["job"]].clear()
                    gone = self._ended_now(f["job"])
                case _:
                    pass
        for job_id in gone:
            self._on_drop(job_id)

    def _change(self, job_id: str, **changes: Any) -> None:
        self._jobs[job_id] = replace(self._jobs[job_id], **changes)

    def _ended_now(self, job_id: str) -> list[str]:
        """Returns the older jobs dropped to make room."""
        self._ended[job_id] = None
        self._unclaimed.add(job_id)
        gone = list(islice(self._ended, max(0, len(self._ended) - self._keep_ended)))
        for old in gone:
            self._drop(old)
        return gone

    def on_page(self, page: PageOutputs, doc: PageDocument) -> None:
        with self._lock:
            # the spool keeps the figures
            self._documents[page.page.job_id][page.page.index] = replace(doc, images={})

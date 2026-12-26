"""The server's two sides of a job: ``QueuedJobs`` hands accepted jobs to the node loop,
``JobStore`` follows them through the node's events and keeps their documents.

Both are shared between the HTTP thread and the node thread, behind a lock each.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field, replace
from enum import StrEnum
from itertools import islice
from typing import Any

from schedocr.core.events import Ev, Event
from schedocr.core.jobs import Job
from schedocr.core.units import NS_PER_S
from schedocr.workflow.base import PageDocument, PageOutputs

# How often the node loop looks for new jobs while it has nothing else to do: the most an
# accepted job waits to reach the planner while the loop is idle (longer while the loop is
# busy, e.g. decoding an image or restarting a worker).
QUEUE_POLL_MS = 5


class ShuttingDownError(RuntimeError):
    pass


class QueuedJobs:
    """A job source fed by the HTTP side; finished once closed and drained."""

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


@dataclass(slots=True)
class JobRecord:
    job: str
    pages: int
    arrival_ns: int
    deadline_ns: int
    files: tuple[str, ...]  # the client's names
    sizes: tuple[tuple[int, int], ...]  # width and height of each page
    submitted: float  # wall clock, Unix time
    state: State = State.QUEUED
    pages_done: int = 0
    latency_ns: int | None = None
    on_time: bool | None = None
    reason: str | None = None
    documents: dict[int, PageDocument] = field(default_factory=dict)
    claimed: bool = False  # ended, and its result (or, if it failed, its status) was asked for

    @property
    def ended(self) -> bool:
        return self.state in (State.DONE, State.FAILED)

    def status(self, now_ns: int) -> dict[str, Any]:
        return {
            "job": self.job,
            "files": list(self.files),
            "submitted": self.submitted,
            "state": str(self.state),
            "pages": self.pages,
            "pages_done": self.pages_done,
            "deadline_in_s": (self.deadline_ns - now_ns) / NS_PER_S,  # negative once passed
            "latency_s": None if self.latency_ns is None else self.latency_ns / NS_PER_S,
            "on_time": self.on_time,
            "reason": self.reason,
        }

    def result(self) -> dict[str, Any]:
        return {
            "job": self.job,
            "pages": [
                {
                    "index": i,
                    "width": self.sizes[i][0],
                    "height": self.sizes[i][1],
                    "markdown": d.markdown,
                    "blocks": [asdict(b) for b in d.blocks],
                }
                for i, d in sorted(self.documents.items())
            ],
        }


class JobStore:
    """A node sink: every accepted job's state and, once done, its documents. Ended jobs are
    kept until a client forgets them, or until more than ``keep_ended`` have ended (the
    oldest go first). ``on_drop`` is told of every job dropped, before its id can be taken
    again (it is called with the store locked: it must not call the store)."""

    def __init__(
        self, keep_ended: int = 10_000, on_drop: Callable[[str], None] = lambda job_id: None
    ) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, JobRecord] = {}
        self._ended: deque[tuple[str, JobRecord]] = deque()
        self._keep_ended = keep_ended
        self._on_drop = on_drop

    def add(self, job: Job, files: Sequence[str] = ()) -> bool:
        """Record an accepted job; False if its id is taken."""
        with self._lock:
            if job.job_id in self._jobs:
                return False
            self._jobs[job.job_id] = JobRecord(
                job.job_id,
                len(job.pages),
                job.arrival_ns,
                job.deadline_ns,
                tuple(files),
                tuple((p.width, p.height) for p in job.pages),
                time.time(),
            )
            return True

    def discard(self, job_id: str) -> None:
        """Drop a job that was recorded but never queued."""
        with self._lock:
            self._jobs.pop(job_id, None)

    def taken(self, job_id: str) -> bool:
        with self._lock:
            return job_id in self._jobs

    def status(self, job_id: str, now_ns: int) -> dict[str, Any] | None:
        """The job's state now; None if unknown."""
        with self._lock:
            record = self._jobs.get(job_id)
            if record is None:
                return None
            return self._told(record, now_ns)

    def latest(self, n: int, now_ns: int) -> list[dict[str, Any]]:
        """The states of the ``n`` jobs accepted last, the newest first."""
        with self._lock:
            return [self._told(r, now_ns) for r in islice(reversed(self._jobs.values()), n)]

    @staticmethod
    def _told(record: JobRecord, now_ns: int) -> dict[str, Any]:
        """The status of a record, about to be given to a client."""
        if record.state is State.FAILED:
            record.claimed = True  # there is no result to ask for
        return record.status(now_ns)

    def result(self, job_id: str, now_ns: int) -> tuple[State, dict[str, Any]] | None:
        """The job's documents if it is done, else its status; None if unknown."""
        with self._lock:
            record = self._jobs.get(job_id)
            if record is None:
                return None
            body = record.result() if record.state is State.DONE else record.status(now_ns)
            record.claimed = record.ended
            return record.state, body

    def forget(self, job_id: str) -> bool | None:
        """Drop an ended job and its documents: True; False if it has not ended; None if
        unknown."""
        with self._lock:
            record = self._jobs.get(job_id)
            if record is None:
                return None
            if not record.ended:
                return False
            del self._jobs[job_id]
            record.documents.clear()  # the record itself stays queued in _ended until its turn
            self._on_drop(job_id)
            return True

    def unclaimed(self) -> int:
        """Ended jobs no client has heard of: a done job whose result, or a failed one whose
        status or result, was not asked for (nor the job forgotten)."""
        with self._lock:
            return sum(r.ended and not r.claimed for r in self._jobs.values())

    def counts(self) -> dict[str, int]:
        with self._lock:
            counts = {str(s): 0 for s in State}
            for record in self._jobs.values():
                counts[str(record.state)] += 1
            return counts

    # --- node sink -------------------------------------------------------------------------

    def on_event(self, event: Event) -> None:
        if event.ev not in (Ev.JOB_ARRIVED, Ev.PAGE_DONE, Ev.JOB_DONE, Ev.JOB_FAILED):
            return
        job_id = str(event.fields["job"])
        with self._lock:
            record = self._jobs.get(job_id)
            if record is None:
                return
            match event.ev:
                case Ev.JOB_ARRIVED:
                    record.state = State.RUNNING
                case Ev.PAGE_DONE:
                    record.pages_done += 1
                case Ev.JOB_DONE:
                    record.state = State.DONE
                    record.latency_ns = int(event.fields["latency_ns"])
                    record.on_time = bool(event.fields["on_time"])
                case Ev.JOB_FAILED:
                    record.state = State.FAILED
                    record.latency_ns = int(event.fields["latency_ns"])
                    record.on_time = False
                    record.reason = str(event.fields["reason"])
                    record.documents.clear()
            if record.ended:
                self._ended.append((job_id, record))
                while len(self._ended) > self._keep_ended:
                    old, old_record = self._ended.popleft()
                    if self._jobs.get(old) is old_record:  # not forgotten and reused since
                        del self._jobs[old]
                        self._on_drop(old)

    def on_page(self, page: PageOutputs, doc: PageDocument) -> None:
        with self._lock:
            record = self._jobs.get(page.page.job_id)
            if record is not None:
                # the figures are on disk (Spool), not here
                record.documents[page.page.index] = replace(doc, images={})

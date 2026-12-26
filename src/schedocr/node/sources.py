"""Where a node's jobs come from (02-architecture §2.2). The node loop asks its source for
the jobs due now, and how long it may wait before asking again."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol

from schedocr.core.jobs import Job

# The loop never sleeps longer than its own idle wait; this means "nothing due".
NOTHING_DUE_MS = 1_000_000


class JobSource(Protocol):
    @property
    def finished(self) -> bool:
        """No job will come any more."""
        ...

    def poll(self, now_ns: int) -> list[Job]:
        """Jobs due by ``now_ns`` (the node's clock, from the start of the run). A job id
        comes once in a run: what is still said of a job that has ended is never taken for
        another."""
        ...

    def wait_ms(self, now_ns: int) -> int:
        """How long the loop may block before polling again."""
        ...


@dataclass(frozen=True, slots=True)
class Arrival:
    at_ns: int  # since the start of the run
    job: Job


class ScheduledJobs:
    """Jobs whose arrival times are known in advance (``parse``: all at once)."""

    def __init__(self, arrivals: Iterable[Arrival]) -> None:
        self._pending = deque(sorted(arrivals, key=lambda a: a.at_ns))

    @property
    def finished(self) -> bool:
        return not self._pending

    def poll(self, now_ns: int) -> list[Job]:
        due = []
        while self._pending and self._pending[0].at_ns <= now_ns:
            due.append(self._pending.popleft().job)
        return due

    def wait_ms(self, now_ns: int) -> int:
        if not self._pending:
            return NOTHING_DUE_MS
        return max(0, (self._pending[0].at_ns - now_ns) // 1_000_000)

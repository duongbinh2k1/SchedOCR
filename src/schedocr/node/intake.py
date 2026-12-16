"""Where a node's jobs come from: a trace replayed on the node's clock, or a dispatcher
(phase 2). The node loop asks its intake for the jobs due now and tells it how jobs ended."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Protocol

from schedocr.core.ids import JobId
from schedocr.core.jobs import Job
from schedocr.core.report import NodeReport


@dataclass(frozen=True, slots=True)
class Arrival:
    at_ns: int  # since the start of the run
    job: Job


class Intake(Protocol):
    @property
    def finished(self) -> bool:
        """No job will come any more."""
        ...

    def poll(self, now_ns: int, report: Callable[[], NodeReport]) -> list[Job]:
        """Jobs due by ``now_ns``; ``report`` gives the node's state if the intake wants it."""
        ...

    def wait_ms(self, now_ns: int) -> int:
        """How long the loop may block before polling again."""
        ...

    def ended(self, job_id: JobId, how: str, now_ns: int) -> None:
        """The job is done, failed or rejected (``how`` is the event name)."""
        ...


class TraceIntake:
    """Arrivals known in advance (trace replay on one node)."""

    def __init__(self, arrivals: Iterable[Arrival]) -> None:
        self._pending = deque(sorted(arrivals, key=lambda a: a.at_ns))

    @property
    def finished(self) -> bool:
        return not self._pending

    def poll(self, now_ns: int, report: Callable[[], NodeReport]) -> list[Job]:
        due = []
        while self._pending and self._pending[0].at_ns <= now_ns:
            due.append(self._pending.popleft().job)
        return due

    def wait_ms(self, now_ns: int) -> int:
        if not self._pending:
            return 1_000_000
        return max(0, (self._pending[0].at_ns - now_ns) // 1_000_000)

    def ended(self, job_id: JobId, how: str, now_ns: int) -> None:
        pass

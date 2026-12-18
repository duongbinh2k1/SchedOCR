"""Where a node's jobs come from: a trace replayed on the node's clock. The node loop asks
for the jobs due now."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass

from schedocr.core.jobs import Job


@dataclass(frozen=True, slots=True)
class Arrival:
    at_ns: int  # since the start of the run
    job: Job


class TraceIntake:
    """Arrivals known in advance."""

    def __init__(self, arrivals: Iterable[Arrival]) -> None:
        self._pending = deque(sorted(arrivals, key=lambda a: a.at_ns))

    @property
    def finished(self) -> bool:
        """No job will come any more."""
        return not self._pending

    def poll(self, now_ns: int) -> list[Job]:
        """Jobs due by ``now_ns``."""
        due = []
        while self._pending and self._pending[0].at_ns <= now_ns:
            due.append(self._pending.popleft().job)
        return due

    def wait_ms(self, now_ns: int) -> int:
        """How long the loop may block before polling again."""
        if not self._pending:
            return 1_000_000
        return max(0, (self._pending[0].at_ns - now_ns) // 1_000_000)

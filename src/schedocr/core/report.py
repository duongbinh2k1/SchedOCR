"""What a node tells the dispatcher about itself (02-architecture §2.6), about once a second.

Plain values only, so it crosses process and network boundaries as it is.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class WorkerReport:
    worker: str
    alive: bool
    kinds: tuple[str, ...]  # kinds it runs (placement)
    resident: tuple[str, ...]  # model keys loaded
    free_bytes: int  # budget left after the context and resident weights


@dataclass(frozen=True, slots=True)
class JobReport:
    job: str
    deadline_ns: int
    pages_left: int


@dataclass(frozen=True, slots=True)
class NodeReport:
    node: str
    ts_ns: int  # node clock at the report
    workers: tuple[WorkerReport, ...]
    jobs: tuple[JobReport, ...]  # admitted, unfinished
    page_gpu_ns: float | None  # measured GPU time per page; None before a page has finished
    queued_ns: float  # GPU time of queued and expected tasks (learned fan-out)
    cold_ns: int  # time to load the models every page needs first, if none is resident

    @property
    def live_workers(self) -> int:
        return sum(w.alive for w in self.workers)

    @property
    def pages_left(self) -> int:
        return sum(j.pages_left for j in self.jobs)

    def pages_due_by(self, deadline_ns: int) -> int:
        """Pages left of jobs due no later than ``deadline_ns``."""
        return sum(j.pages_left for j in self.jobs if j.deadline_ns <= deadline_ns)

"""Routing policies: where a new job goes (03-design §3.15)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Protocol

from schedocr.core.jobs import Job
from schedocr.core.report import JobReport, NodeReport


@dataclass(frozen=True, slots=True)
class Candidate:
    """A live node as the dispatcher sees it: its last report plus the jobs routed to it
    that the report does not show yet."""

    report: NodeReport
    routed: tuple[JobReport, ...] = ()

    @property
    def node(self) -> str:
        return self.report.node

    @property
    def pages_left(self) -> int:
        return self.report.pages_left + sum(j.pages_left for j in self.routed)

    def pages_due_by(self, deadline_ns: int) -> int:
        own = sum(j.pages_left for j in self.routed if j.deadline_ns <= deadline_ns)
        return self.report.pages_due_by(deadline_ns) + own


class Router(Protocol):
    def choose(self, job: Job, nodes: Sequence[Candidate]) -> str:
        """The node for ``job``; ``nodes`` is not empty."""
        ...


@dataclass(slots=True)
class RoundRobin:
    _last: str | None = field(default=None, init=False)

    def choose(self, job: Job, nodes: Sequence[Candidate]) -> str:
        names = sorted(n.node for n in nodes)
        after = [n for n in names if self._last is None or n > self._last]
        self._last = (after or names)[0]
        return self._last


class LeastLoaded:
    """Fewest pages left."""

    def choose(self, job: Job, nodes: Sequence[Candidate]) -> str:
        return min(nodes, key=lambda n: (n.pages_left, n.node)).node


class StateAware:
    """Earliest predicted finish: the work due before the job's deadline plus the job itself,
    at the node's measured GPU time per page over its live workers, plus loading what every
    page needs first if it is not resident. A node without a measured page time is assumed
    as fast as the others; with nothing measured anywhere this is least-loaded."""

    def choose(self, job: Job, nodes: Sequence[Candidate]) -> str:
        known = [n.report.page_gpu_ns for n in nodes if n.report.page_gpu_ns is not None]
        if not known:
            return LeastLoaded().choose(job, nodes)
        typical = sum(known) / len(known)

        def finish(n: Candidate) -> float:
            page_ns = n.report.page_gpu_ns or typical
            pages = n.pages_due_by(job.deadline_ns) + len(job.pages)
            return n.report.cold_ns + pages * page_ns / max(1, n.report.live_workers)

        return min(nodes, key=lambda n: (finish(n), n.pages_left, n.node)).node


ROUTERS: dict[str, Callable[[], Router]] = {
    "rr": RoundRobin,
    "ll": LeastLoaded,
    "state": StateAware,
}

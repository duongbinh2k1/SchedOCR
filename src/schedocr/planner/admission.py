"""Admission control (03-design §3.9): on arrival, admit a job or reject it at once.

The planner estimates GPU work from what it has measured (GPU time per finished page) and
hands a policy an :class:`AdmissionView`; until a page has finished there is no estimate and
every job is admitted. Rejected jobs count as late in every report.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

from schedocr.core.jobs import Job

HORIZON_NS = 120_000_000_000  # `horizon`: GPU time queued per worker beyond which jobs wait out


@dataclass(frozen=True, slots=True)
class AdmissionView:
    now_ns: int
    job: Job
    page_gpu_ns: float | None  # measured GPU time per page; None: nothing measured yet
    pages_ahead: int  # pages left of admitted jobs due no later than this one
    pages_queued: int  # pages left of every admitted job
    workers: int  # live workers

    def finish_ns(self) -> float | None:
        """When the job would finish if the workers did the work ahead of it first."""
        if self.page_gpu_ns is None:
            return None
        work = (self.pages_ahead + len(self.job.pages)) * self.page_gpu_ns
        return self.now_ns + work / max(1, self.workers)


class Admission(Protocol):
    def reject(self, view: AdmissionView) -> str | None:
        """Why the job is rejected; None: admitted."""
        ...


class AdmitAll:
    def reject(self, view: AdmissionView) -> str | None:
        return None


class RejectLate:
    """Reject a job predicted to miss its deadline because of work ahead of it (a job late
    on an idle node is admitted: rejecting it gains nothing)."""

    def reject(self, view: AdmissionView) -> str | None:
        finish = view.finish_ns()
        if finish is None or view.pages_ahead == 0 or finish <= view.job.deadline_ns:
            return None
        late_s = (finish - view.job.deadline_ns) / 1e9
        return f"predicted {late_s:.0f} s late behind {view.pages_ahead} pages"


@dataclass(frozen=True, slots=True)
class Horizon:
    """Reject while the queued GPU work per worker exceeds a horizon."""

    horizon_ns: int = HORIZON_NS

    def reject(self, view: AdmissionView) -> str | None:
        if view.page_gpu_ns is None:
            return None
        queued = view.pages_queued * view.page_gpu_ns / max(1, view.workers)
        if queued <= self.horizon_ns:
            return None
        return f"{queued / 1e9:.0f} s of GPU work queued per worker"


ADMISSIONS: dict[str, Callable[[], Admission]] = {
    "off": AdmitAll,
    "late": RejectLate,
    "horizon": Horizon,
}

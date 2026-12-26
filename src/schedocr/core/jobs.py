"""Jobs, pages and tasks: what flows through the system."""

from __future__ import annotations

from dataclasses import dataclass, field

from schedocr.core.ids import JobId, PageId, TaskId
from schedocr.core.kinds import TaskKind
from schedocr.core.units import NS_PER_S


@dataclass(frozen=True, slots=True)
class Slo:
    """How a job's deadline is set: arrival + base + an allowance per page."""

    base_ns: int = 10 * NS_PER_S
    per_page_ns: int = 5 * NS_PER_S

    def deadline_ns(self, arrival_ns: int, pages: int) -> int:
        if pages < 1:
            raise ValueError("a job has at least one page")
        return arrival_ns + self.base_ns + self.per_page_ns * pages


DEFAULT_SLO = Slo()
# Jobs of at most this many pages are reported apart (04-experiments §4.5).
SHORT_JOB_PAGES = 2


@dataclass(frozen=True, slots=True)
class Page:
    page_id: PageId
    job_id: JobId
    index: int  # position in the job, from 0
    width: int  # pixels
    height: int


@dataclass(frozen=True, slots=True)
class Job:
    job_id: JobId
    pages: tuple[Page, ...]
    arrival_ns: int
    deadline_ns: int

    def __post_init__(self) -> None:
        if not self.pages:
            raise ValueError(f"{self.job_id}: a job has at least one page")
        if any(p.job_id != self.job_id for p in self.pages):
            raise ValueError(f"{self.job_id}: a page belongs to another job")
        if self.deadline_ns < self.arrival_ns:
            raise ValueError(f"{self.job_id}: deadline before arrival")

    @classmethod
    def arrive(
        cls, job_id: JobId, pages: tuple[Page, ...], arrival_ns: int, slo: Slo = DEFAULT_SLO
    ) -> Job:
        return cls(job_id, pages, arrival_ns, slo.deadline_ns(arrival_ns, len(pages)))


@dataclass(frozen=True, slots=True)
class Task:
    """One input for one model: a page (layout, text_det) or a crop of it (the others)."""

    task_id: TaskId
    kind: TaskKind
    page_id: PageId
    job_id: JobId
    width: int  # input size in pixels, before the model's resize
    height: int
    box: tuple[int, int, int, int] | None = None  # x0, y0, x1, y1; None: the whole page
    parent: TaskId | None = None
    # for the workflow (layout class, polygon); the planner never reads them
    attrs: dict[str, object] = field(default_factory=dict, compare=False, hash=False)

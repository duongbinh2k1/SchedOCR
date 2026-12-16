"""Jobs, pages and tasks: what flows through the system."""

from __future__ import annotations

from dataclasses import dataclass, field

from schedocr.core.ids import JobId, PageId, TaskId
from schedocr.core.kinds import TaskKind
from schedocr.core.units import NS_PER_S

# Per-job deadline: arrival + base + per-page allowance.
DEADLINE_BASE_NS = 10 * NS_PER_S
DEADLINE_PER_PAGE_NS = 5 * NS_PER_S


def deadline_ns(arrival_ns: int, pages: int) -> int:
    """The SLO deadline of a job of ``pages`` pages that arrived at ``arrival_ns``."""
    if pages < 1:
        raise ValueError("a job has at least one page")
    return arrival_ns + DEADLINE_BASE_NS + DEADLINE_PER_PAGE_NS * pages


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
    def arrive(cls, job_id: JobId, pages: tuple[Page, ...], arrival_ns: int) -> Job:
        """A job with the standard SLO deadline."""
        return cls(job_id, pages, arrival_ns, deadline_ns(arrival_ns, len(pages)))


@dataclass(frozen=True, slots=True)
class Task:
    """One input for one model: a page (layout, text_det) or a crop of it (the others)."""

    task_id: TaskId
    kind: TaskKind
    page_id: PageId
    job_id: JobId
    deadline_ns: int
    width: int  # input size in pixels, before the model's resize
    height: int
    # Where the input comes from on the page: (x0, y0, x1, y1); None for the whole page.
    box: tuple[int, int, int, int] | None = None
    parent: TaskId | None = None
    # Facts about the input the planner may use (e.g. for output-length prediction).
    hints: tuple[tuple[str, float], ...] = ()
    # Free-form attributes the workflow needs (e.g. layout class, polygon); never read by the
    # planner.
    attrs: dict[str, object] = field(default_factory=dict, compare=False, hash=False)

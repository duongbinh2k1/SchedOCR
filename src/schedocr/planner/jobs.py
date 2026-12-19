"""The planner's book of jobs in flight (03-design §3.2): each job's pages, each page's task
DAG and outputs, the ready queues, and the pages ready for assembly. Job and page events are
emitted here; the planner decides what runs."""

from __future__ import annotations

import itertools
from collections.abc import Callable, Iterable, Sequence

from schedocr.core.contracts import TaskOutput
from schedocr.core.errors import DuplicateJobError
from schedocr.core.events import Ev
from schedocr.core.ids import JobId, PageId, TaskId
from schedocr.core.jobs import Job, Task
from schedocr.core.kinds import TaskKind
from schedocr.planner.policies import Ordering
from schedocr.planner.state import Emit, JobState, OrderKey, PageState, ReadyQueues
from schedocr.workflow.base import PageOutputs, TaskRequest, Workflow


class JobBook:
    def __init__(
        self,
        workflow: Workflow,
        ordering: Ordering,
        emit: Emit,
        forget: Callable[[Iterable[TaskId]], None],
    ) -> None:
        """``forget`` is told the tasks of every page that leaves the book (done or failed)."""
        self._workflow = workflow
        self._ordering = ordering
        self._emit = emit
        self._forget = forget
        self._jobs: dict[JobId, JobState] = {}
        self._pages: dict[PageId, PageState] = {}
        self._page_of_task: dict[TaskId, PageId] = {}
        self._ready: list[PageOutputs] = []
        self._ids = itertools.count(1)
        self._queues = ReadyQueues(self.order_key)

    # --- jobs ----------------------------------------------------------------------------

    def submit(self, job: Job, now_ns: int) -> None:
        """A job arrives: all its pages are registered first, then their root tasks queued."""
        if job.job_id in self._jobs:
            raise DuplicateJobError(f"{job.job_id} submitted twice")
        self._emit(
            Ev.JOB_ARRIVED,
            now_ns,
            job=job.job_id,
            pages=len(job.pages),
            arrival_ns=job.arrival_ns,  # when it was accepted; the event is when it is planned
            deadline_ns=job.deadline_ns,
        )
        self._jobs[job.job_id] = JobState(job, {p.page_id for p in job.pages})
        for page in job.pages:
            self._pages[page.page_id] = PageState(page)
        for page in job.pages:
            self._enqueue(self._workflow.start(job, page, self._new_id))

    def fail(self, job_id: JobId, reason: str, now_ns: int) -> None:
        """Give up on a job: its queued tasks, ready pages and running results are dropped.
        A job already gone is ignored."""
        state = self._jobs.pop(job_id, None)
        if state is None:
            return
        self._queues.remove_job(job_id)
        self._ready = [p for p in self._ready if p.page.job_id != job_id]
        for page_id in state.pages_left:
            self._forget_page(page_id)
        self._emit(
            Ev.JOB_FAILED,
            now_ns,
            job=job_id,
            reason=reason,
            latency_ns=now_ns - state.job.arrival_ns,
        )

    def has_job(self, job_id: JobId) -> bool:
        """The job is in flight (not done, not failed)."""
        return job_id in self._jobs

    @property
    def empty(self) -> bool:
        return not self._jobs

    # --- tasks ---------------------------------------------------------------------------

    def _enqueue(self, tasks: Iterable[Task]) -> None:
        """Queue new tasks of live pages."""
        for task in tasks:
            page = self._pages[task.page_id]
            page.tasks[task.task_id] = task
            page.outstanding += 1
            self._page_of_task[task.task_id] = task.page_id
            self._queues.push(task)

    def requeue(self, tasks: Iterable[Task]) -> None:
        """Queue again tasks that did not finish; those of failed jobs are dropped."""
        for task in tasks:
            if self.live(task.task_id):
                self._queues.push(task)

    def live(self, task_id: TaskId) -> bool:
        """The task belongs to a page still in flight (its job has not failed)."""
        return task_id in self._page_of_task

    def task_done(self, task_id: TaskId, output: TaskOutput) -> tuple[Task, list[Task]] | None:
        """Record a task's output and queue the children it creates; the page becomes ready
        when it has nothing outstanding. None: its job failed while it ran."""
        page_id = self._page_of_task.get(task_id)
        if page_id is None:
            return None
        page = self._pages[page_id]
        task = page.tasks[task_id]
        page.outputs[task_id] = output
        page.outstanding -= 1
        children = self._workflow.children(task, output, self._new_id)
        self._enqueue(children)
        if page.outstanding == 0:
            self._ready.append(PageOutputs(page.page, dict(page.tasks), dict(page.outputs)))
        return task, children

    # --- ready queues (the planner reads them and takes what it runs) -----------------------

    def kinds_ready(self) -> list[TaskKind]:
        """Kinds with queued tasks."""
        return list(self._queues.kinds())

    def head(self, kind: TaskKind) -> Task | None:
        return self._queues.head(kind)

    def head_key(self, kind: TaskKind) -> OrderKey | None:
        return self._queues.head_key(kind)

    def peek(self, kind: TaskKind, n: int) -> list[Task]:
        return self._queues.peek(kind, n)

    def take(self, kind: TaskKind, tasks: Sequence[Task]) -> None:
        """Tasks leave their queue to run."""
        self._queues.take(kind, tasks)

    def queued(self, kind: TaskKind) -> int:
        return self._queues.count(kind)

    def order_key(self, task: Task) -> OrderKey:
        return self._ordering.key(task, self._jobs[task.job_id].job, self._pages[task.page_id].page)

    def _new_id(self) -> TaskId:
        return TaskId(next(self._ids))

    # --- assembly ------------------------------------------------------------------------

    def take_ready(self) -> list[PageOutputs]:
        """Pages whose tasks have all finished, to assemble (each once per time ready)."""
        pages, self._ready = self._ready, []
        return pages

    def extend_page(self, page_id: PageId, requests: Sequence[TaskRequest]) -> None:
        """Assembly of a ready page needs more tasks: queue them on the page."""
        page = self._ready_page(page_id)
        if not requests:
            raise ValueError(f"{page_id}: no tasks requested")
        job = self._jobs[page.page.job_id].job
        tasks = []
        for r in requests:
            x0, y0, x1, y1 = r.box
            inside = 0 <= x0 < x1 <= page.page.width and 0 <= y0 < y1 <= page.page.height
            if r.kind not in self._workflow.kinds or not inside:
                raise ValueError(f"{page_id}: bad task request {r}")
            tasks.append(
                Task(
                    self._new_id(),
                    r.kind,
                    page_id,
                    job.job_id,
                    x1 - x0,
                    y1 - y0,
                    box=r.box,
                    attrs=dict(r.attrs),
                )
            )
        self._enqueue(tasks)

    def complete_page(self, page_id: PageId, now_ns: int) -> None:
        """The ready page is assembled: it is done, and its job when it was the last."""
        page = self._ready_page(page_id)
        state = self._jobs[page.page.job_id]
        job = state.job
        state.pages_left.discard(page_id)
        self._emit(
            Ev.PAGE_DONE, now_ns, page=page_id, job=job.job_id, latency_ns=now_ns - job.arrival_ns
        )
        self._forget_page(page_id)
        if not state.pages_left:
            self._emit(
                Ev.JOB_DONE,
                now_ns,
                job=job.job_id,
                latency_ns=now_ns - job.arrival_ns,
                on_time=now_ns <= job.deadline_ns,
            )
            del self._jobs[job.job_id]

    def _ready_page(self, page_id: PageId) -> PageState:
        page = self._pages.get(page_id)
        if page is None or page.outstanding:
            raise ValueError(f"{page_id} is not ready for assembly")
        return page

    def _forget_page(self, page_id: PageId) -> None:
        page = self._pages.pop(page_id, None)
        if page is not None:
            for task_id in page.tasks:
                self._page_of_task.pop(task_id, None)
            self._forget(page.tasks)

    # --- state dump ----------------------------------------------------------------------

    def describe(self) -> dict[str, object]:
        return {
            "jobs": {str(j): len(s.pages_left) for j, s in self._jobs.items()},
            "ready_pages": len(self._ready),
        }

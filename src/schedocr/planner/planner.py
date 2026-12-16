"""The planner: events in, commands out (03-design §3.1). Pure: no clock, no I/O.

The node feeds it jobs and worker results with their timestamps and sends the commands
``step`` returns. A page whose tasks have all finished is *ready*: the node collects it with
``take_ready`` and has it assembled, then either ``complete_page`` (done) or ``extend_page``
(assembly needs more tasks; the page becomes ready again once they finish). Events for the
log are collected with ``take_events``.
"""

from __future__ import annotations

import itertools
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from schedocr.core.commands import (
    Command,
    Evict,
    Evicted,
    Load,
    Loaded,
    Result,
    Run,
    RunDone,
    RunOom,
    WorkerDied,
)
from schedocr.core.events import Ev, Event
from schedocr.core.ids import JobId, PageId, TaskId, WorkerId
from schedocr.core.jobs import Job, Task
from schedocr.core.kinds import ModelKey, TaskKind
from schedocr.core.profile import ProfileSet
from schedocr.planner.policies import Policies
from schedocr.planner.state import JobState, PageState, ReadyQueues, WorkerState
from schedocr.workflow.base import PageOutputs, TaskRequest, Workflow


@dataclass(frozen=True, slots=True)
class WorkerSpec:
    worker_id: WorkerId
    budget_bytes: int
    kinds: frozenset[TaskKind] | None = None  # None: every kind of the workflow


class Planner:
    def __init__(
        self,
        workflow: Workflow,
        profiles: ProfileSet,
        use: Mapping[TaskKind, ModelKey],
        workers: Sequence[WorkerSpec],
        policies: Policies,
    ) -> None:
        missing = [k for k in workflow.kinds if k not in use or use[k] not in profiles]
        if missing:
            raise ValueError(f"no profiled model for {sorted(missing)}")
        self._workflow = workflow
        self._profiles = profiles
        self._use = {k: use[k] for k in workflow.kinds}
        self._policies = policies
        self._workers = {
            w.worker_id: WorkerState(w.worker_id, w.budget_bytes, w.kinds or workflow.kinds)
            for w in workers
        }
        self._jobs: dict[JobId, JobState] = {}
        self._pages: dict[PageId, PageState] = {}
        self._page_of_task: dict[TaskId, PageId] = {}
        self._queues = ReadyQueues(self._order_key)
        self._ids = itertools.count(1)
        self._events: list[Event] = []
        self._ready: list[PageOutputs] = []
        # Largest batch that has not run out of memory, per model (halved on each OOM).
        self._oom_cap: dict[ModelKey, int] = {}
        for w in self._workers.values():
            room = w.free_bytes(profiles.context_bytes)
            if room < max(profiles[m].weights_bytes for m in self._models_of(w)):
                raise ValueError(f"{w.worker_id}: a budget of {w.budget_bytes} B fits no model")

    # --- inputs -------------------------------------------------------------------------

    def submit(self, job: Job, now_ns: int) -> None:
        """Admit a job: register all its pages first, then queue their root tasks."""
        if job.job_id in self._jobs:
            raise ValueError(f"{job.job_id} submitted twice")
        self._emit(
            Ev.JOB_ARRIVED,
            now_ns,
            job=job.job_id,
            pages=len(job.pages),
            deadline_ns=job.deadline_ns,
        )
        self._jobs[job.job_id] = JobState(job, {p.page_id for p in job.pages})
        for page in job.pages:
            self._pages[page.page_id] = PageState(page)
        self._emit(Ev.JOB_ADMITTED, now_ns, job=job.job_id)
        for page in job.pages:
            self._enqueue(self._workflow.start(job, page, self._new_id))

    def on_result(self, result: Result, now_ns: int) -> None:
        worker = self._workers[result.worker]
        command, worker.running = worker.running, None
        match result:
            case Loaded():
                # accounting uses the profiled weights: a reading taken right after a load
                # is unreliable (NVML lags on WSL2); the reported bytes go to the log only
                worker.resident[result.model] = self._profiles[result.model].weights_bytes
                worker.last_used_ns[result.model] = now_ns
                self._emit(
                    Ev.LOAD,
                    now_ns,
                    worker=worker.worker_id,
                    model=str(result.model),
                    bytes=result.weights_bytes,
                    time_ns=result.timing.wall_ns,
                )
            case Evicted():
                worker.resident.pop(result.model, None)
                worker.last_used_ns.pop(result.model, None)
                self._emit(
                    Ev.EVICT,
                    now_ns,
                    worker=worker.worker_id,
                    model=str(result.model),
                    time_ns=result.timing.wall_ns,
                )
            case RunDone():
                self._run_done(worker, result, now_ns)
            case RunOom():
                self._run_oom(worker, result, now_ns)
            case WorkerDied():
                worker.alive = False
                worker.resident.clear()
                self._emit(Ev.WORKER_DIED, now_ns, worker=worker.worker_id, reason=result.reason)
                if isinstance(command, Run):
                    self._requeue(command.tasks)

    # --- decisions ----------------------------------------------------------------------

    def step(self, now_ns: int) -> list[Command]:
        """One command for each idle worker that has something to do."""
        commands: list[Command] = []
        for worker in self._workers.values():
            if not worker.idle:
                continue
            command = self._next_command(worker, now_ns)
            if command is not None:
                worker.running = command
                commands.append(command)
        return commands

    def _next_command(self, worker: WorkerState, now_ns: int) -> Command | None:
        weights = {m: self._profiles[m].weights_bytes for m in self._models_of(worker)}
        for model in self._policies.residency.preload(worker, weights):
            if self._fits(worker, model):
                return Load(worker.worker_id, model)
        kind = self._next_kind(worker)
        if kind is None:
            return None
        model = self._use[kind]
        if model not in worker.resident:
            if self._fits(worker, model):
                return Load(worker.worker_id, model)
            victim = self._policies.residency.victim(worker, model)
            if victim is not None:
                return Evict(worker.worker_id, victim)
            # nothing may be evicted: the work can never run here
            head = self._queues.head(kind)
            assert head is not None
            self._fail_job(head.job_id, f"{model} does not fit {worker.worker_id}", now_ns)
            return self._next_command(worker, now_ns)
        n = self._policies.batching.size(model, worker, self._queues.count(kind))
        n = min(n, self._oom_cap.get(model, n))
        tasks = tuple(self._queues.pop(kind, n))
        worker.last_used_ns[model] = now_ns
        self._emit(
            Ev.BATCH_START, now_ns, worker=worker.worker_id, model=str(model), size=len(tasks)
        )
        return Run(worker.worker_id, model, tasks)

    def _next_kind(self, worker: WorkerState) -> TaskKind | None:
        """The kind whose head task comes first in the ordering, among those it may run."""
        candidates = [k for k in self._queues.kinds() if k in worker.kinds]
        return min(candidates, key=lambda k: self._queues.head_key(k) or (), default=None)

    def _fits(self, worker: WorkerState, model: ModelKey) -> bool:
        return self._profiles[model].weights_bytes <= worker.free_bytes(
            self._profiles.context_bytes
        )

    # --- results ------------------------------------------------------------------------

    def _run_done(self, worker: WorkerState, result: RunDone, now_ns: int) -> None:
        self._emit(
            Ev.BATCH_DONE,
            now_ns,
            worker=worker.worker_id,
            model=str(result.model),
            size=len(result.outputs),
            wall_ns=result.timing.wall_ns,
            compute_ns=result.timing.compute_ns,
            peak_bytes=result.peak_bytes,
            max_out=max(o.output_tokens for o in result.outputs.values()),
        )
        for task_id, output in result.outputs.items():
            page = self._page_of(task_id)
            if page is None:
                continue  # its job failed while the batch ran
            task = page.tasks[task_id]
            page.outputs[task_id] = output
            page.outstanding -= 1
            self._enqueue(self._workflow.children(task, output, self._new_id))
            if page.outstanding == 0:
                self._ready.append(PageOutputs(page.page, dict(page.tasks), dict(page.outputs)))

    def _run_oom(self, worker: WorkerState, result: RunOom, now_ns: int) -> None:
        """Skeleton recovery: a batch is requeued and the model's batch size halved; a single
        input that does not fit fails its job (§3.7 adds per-input floors and lets the cap
        recover)."""
        self._emit(
            Ev.OOM, now_ns, worker=worker.worker_id, model=str(result.model), size=len(result.tasks)
        )
        if len(result.tasks) == 1:
            task = result.tasks[0]
            if task.job_id in self._jobs:
                self._fail_job(
                    task.job_id, f"{task.task_id} does not fit {worker.worker_id}", now_ns
                )
            return
        self._oom_cap[result.model] = len(result.tasks) // 2
        self._requeue(result.tasks)

    # --- assembly -----------------------------------------------------------------------

    def extend_page(self, page_id: PageId, requests: Sequence[TaskRequest], now_ns: int) -> None:
        """Assembly of a ready page needs more tasks: queue them on the page."""
        page = self._ready_page(page_id)
        if not requests:
            raise ValueError(f"{page_id}: no tasks requested")
        state = self._jobs[page.page.job_id]
        tasks = []
        for r in requests:
            x0, y0, x1, y1 = r.box
            if r.kind not in self._workflow.kinds or x1 <= x0 or y1 <= y0:
                raise ValueError(f"{page_id}: bad task request {r}")
            tasks.append(
                Task(
                    self._new_id(),
                    r.kind,
                    page_id,
                    state.job.job_id,
                    state.job.deadline_ns,
                    x1 - x0,
                    y1 - y0,
                    box=r.box,
                    attrs=dict(r.attrs),
                )
            )
        self._enqueue(tasks)

    def complete_page(self, page_id: PageId, now_ns: int) -> None:
        """The ready page is assembled: it is done."""
        page = self._ready_page(page_id)
        state = self._jobs[page.page.job_id]
        state.pages_left.discard(page_id)
        self._emit(
            Ev.PAGE_DONE,
            now_ns,
            page=page_id,
            job=state.job.job_id,
            latency_ns=now_ns - state.job.arrival_ns,
        )
        self._forget_page(page_id)
        if not state.pages_left:
            latency = now_ns - state.job.arrival_ns
            self._emit(
                Ev.JOB_DONE,
                now_ns,
                job=state.job.job_id,
                latency_ns=latency,
                on_time=now_ns <= state.job.deadline_ns,
            )
            del self._jobs[state.job.job_id]

    def fail_job(self, job_id: JobId, reason: str, now_ns: int) -> None:
        """Give up on a job (e.g. its assembly failed); a job already gone is ignored."""
        if job_id in self._jobs:
            self._fail_job(job_id, reason, now_ns)

    def _ready_page(self, page_id: PageId) -> PageState:
        page = self._pages.get(page_id)
        if page is None or page.outstanding:
            raise ValueError(f"{page_id} is not ready for assembly")
        return page

    def _fail_job(self, job_id: JobId, reason: str, now_ns: int) -> None:
        state = self._jobs.pop(job_id)
        self._queues.remove_job(job_id)
        for page_id in state.pages_left:
            self._forget_page(page_id)
        self._emit(
            Ev.JOB_FAILED,
            now_ns,
            job=job_id,
            reason=reason,
            latency_ns=now_ns - state.job.arrival_ns,
        )

    # --- bookkeeping --------------------------------------------------------------------

    def _enqueue(self, tasks: Iterable[Task]) -> None:
        """Queue new tasks of live pages."""
        for task in tasks:
            page = self._pages[task.page_id]
            page.tasks[task.task_id] = task
            page.outstanding += 1
            self._page_of_task[task.task_id] = task.page_id
            self._queues.push(task)

    def _requeue(self, tasks: Iterable[Task]) -> None:
        """Queue again tasks that did not finish; those of failed jobs are dropped."""
        for task in tasks:
            if task.task_id in self._page_of_task:
                self._queues.push(task)

    def _page_of(self, task_id: TaskId) -> PageState | None:
        page_id = self._page_of_task.get(task_id)
        return None if page_id is None else self._pages[page_id]

    def _forget_page(self, page_id: PageId) -> None:
        page = self._pages.pop(page_id, None)
        if page is not None:
            for task_id in page.tasks:
                self._page_of_task.pop(task_id, None)

    def _order_key(self, task: Task) -> tuple[int, ...]:
        return self._policies.ordering.key(
            task, self._jobs[task.job_id].job, self._pages[task.page_id].page
        )

    def _models_of(self, worker: WorkerState) -> list[ModelKey]:
        return [self._use[k] for k in sorted(worker.kinds)]

    def _new_id(self) -> TaskId:
        return TaskId(next(self._ids))

    def _emit(self, ev: Ev, now_ns: int, **fields: object) -> None:
        self._events.append(Event(ev, now_ns, fields))

    # --- outputs ------------------------------------------------------------------------

    def take_events(self) -> list[Event]:
        events, self._events = self._events, []
        return events

    def take_ready(self) -> list[PageOutputs]:
        """Pages whose tasks have all finished, to assemble (each once per time ready)."""
        pages, self._ready = self._ready, []
        return pages

    @property
    def idle(self) -> bool:
        """No job in flight and no command running."""
        return not self._jobs and all(w.running is None for w in self._workers.values())

    @property
    def can_progress(self) -> bool:
        """Some worker is alive (work left with none alive can never finish)."""
        return any(w.alive for w in self._workers.values())

"""The planner: events in, commands out (03-design §3.1). Pure: no clock, no I/O.

The node feeds it jobs and worker results with their timestamps and sends the commands
``step`` returns. A page whose tasks have all finished is *ready*: the node collects it with
``take_ready`` and has it assembled, then either ``complete_page`` (done) or ``extend_page``
(assembly needs more tasks; the page becomes ready again once they finish). Events for the
log are collected with ``take_events``.
"""

from __future__ import annotations

import itertools
from collections import Counter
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
from schedocr.core.report import JobReport, NodeReport, WorkerReport
from schedocr.planner.admission import AdmissionView
from schedocr.planner.placement import LONG_BATCH_NS, PlacementView
from schedocr.planner.policies import Policies
from schedocr.planner.state import JobState, PageState, ReadyQueues, WorkerState
from schedocr.planner.stats import KindStats
from schedocr.workflow.base import PageOutputs, TaskRequest, Workflow


@dataclass(frozen=True, slots=True)
class WorkerSpec:
    worker_id: WorkerId
    budget_bytes: int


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
            w.worker_id: WorkerState(w.worker_id, w.budget_bytes, frozenset()) for w in workers
        }
        self._jobs: dict[JobId, JobState] = {}
        self._pages: dict[PageId, PageState] = {}
        self._page_of_task: dict[TaskId, PageId] = {}
        self._queues = ReadyQueues(self._order_key)
        self._ids = itertools.count(1)
        self._events: list[Event] = []
        self._ready: list[PageOutputs] = []
        # Free memory when each worker's current batch was sent (for OOM floors).
        self._room: dict[WorkerId, int] = {}
        # tasks that were running when a worker died: run alone after that; a second death
        # fails their job (02-architecture §2.5)
        self._crashed: set[TaskId] = set()
        # kinds a live worker took over from a dead one, given back when it restarts
        self._covering: dict[WorkerId, dict[WorkerId, frozenset[TaskKind]]] = {}
        self._stats = KindStats()
        self._fit_kinds = {
            w.worker_id: frozenset(
                k
                for k in workflow.kinds
                if profiles[self._use[k]].weights_bytes <= w.free_bytes(profiles.context_bytes)
            )
            for w in self._workers.values()
        }
        for w, kinds in self._fit_kinds.items():
            if kinds != workflow.kinds:
                raise ValueError(
                    f"{w}: a budget that fits no model of {sorted(workflow.kinds - kinds)}"
                )
        self._place(policies.placement.initial(self._placement_view(0)), 0)

    # --- inputs -------------------------------------------------------------------------

    def submit(self, job: Job, now_ns: int) -> bool:
        """A job arrives: admitted (all its pages registered first, then their root tasks
        queued) or rejected at once by the admission policy (§3.9). True: admitted."""
        if job.job_id in self._jobs:
            raise ValueError(f"{job.job_id} submitted twice")
        self._emit(
            Ev.JOB_ARRIVED,
            now_ns,
            job=job.job_id,
            pages=len(job.pages),
            deadline_ns=job.deadline_ns,
        )
        view = self._admission_view(job, now_ns)
        reason = self._policies.admission.reject(view)
        if reason is not None:
            finish = view.finish_ns()
            self._emit(
                Ev.JOB_REJECTED,
                now_ns,
                job=job.job_id,
                reason=reason,
                predicted_finish_ns=None if finish is None else round(finish),
            )
            return False
        self._jobs[job.job_id] = JobState(job, {p.page_id for p in job.pages})
        for page in job.pages:
            self._pages[page.page_id] = PageState(page)
        self._emit(Ev.JOB_ADMITTED, now_ns, job=job.job_id)
        for page in job.pages:
            self._enqueue(self._workflow.start(job, page, self._new_id))
        return True

    def _admission_view(self, job: Job, now_ns: int) -> AdmissionView:
        ahead = queued = 0
        for state in self._jobs.values():
            queued += len(state.pages_left)
            if state.job.deadline_ns <= job.deadline_ns:
                ahead += len(state.pages_left)
        return AdmissionView(
            now_ns=now_ns,
            job=job,
            page_gpu_ns=self._stats.page_ns,
            pages_ahead=ahead,
            pages_queued=queued,
            workers=sum(w.alive for w in self._workers.values()),
        )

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
                self._worker_died(worker, command, result.reason, now_ns)

    def worker_restarted(self, worker_id: WorkerId, now_ns: int) -> None:
        """The node replaced a dead worker's process: it runs its former kinds again, empty."""
        worker = self._workers[worker_id]
        if worker.alive:
            raise ValueError(f"{worker_id} is alive")
        worker.alive = True
        worker.running = None
        self._emit(Ev.WORKER_RESTARTED, now_ns, worker=worker_id)
        given = self._covering.pop(worker_id, {})
        kinds = {w: self._workers[w].kinds - k for w, k in given.items()}
        self._place({w: k for w, k in kinds.items() if k}, now_ns)

    def _worker_died(
        self, worker: WorkerState, command: Command | None, reason: str, now_ns: int
    ) -> None:
        worker.alive = False
        worker.resident.clear()
        worker.last_used_ns.clear()
        self._room.pop(worker.worker_id, None)
        self._emit(Ev.WORKER_DIED, now_ns, worker=worker.worker_id, reason=reason)
        if isinstance(command, Run):
            again = []
            for task in command.tasks:
                if task.task_id not in self._page_of_task:
                    continue  # its job already failed
                if task.task_id in self._crashed:
                    self._fail_job(
                        task.job_id, f"task {task.task_id} crashed a worker twice", now_ns
                    )
                else:
                    self._crashed.add(task.task_id)
                    again.append(task)
            self._requeue(again)
        self._cover(now_ns)

    def _cover(self, now_ns: int) -> None:
        """Every kind runs on some live worker: a kind left only on dead workers goes to the
        live worker that fits it and runs the fewest kinds."""
        live = [w for w in self._workers.values() if w.alive]
        if not live:
            return
        covered = frozenset().union(*(w.kinds for w in live))
        new = {w.worker_id: w.kinds for w in live}
        for kind in sorted(self._workflow.kinds - covered):
            fits = [w for w in new if kind in self._fit_kinds[w]]
            if not fits:
                continue  # no live worker can hold its model; its jobs fail when it is chosen
            taker = min(fits, key=lambda w: (len(new[w]), w))
            new[taker] = new[taker] | {kind}
            owners = [w.worker_id for w in self._workers.values() if kind in w.kinds]
            for owner in owners:
                given = self._covering.setdefault(owner, {})
                given[taker] = given.get(taker, frozenset()) | {kind}
        self._place(new, now_ns)

    # --- decisions ----------------------------------------------------------------------

    def step(self, now_ns: int) -> list[Command]:
        """One command for each idle worker that has something to do."""
        update = self._policies.placement.update(self._placement_view(now_ns))
        if update is not None:
            self._place(update, now_ns)
        self._cover(now_ns)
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
        for model in sorted(worker.resident):
            if model.kind not in worker.kinds:
                return Evict(worker.worker_id, model)  # its kind moved away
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
            victim = self._policies.residency.victim(worker, model, self._next_use)
            if victim is not None:
                return Evict(worker.worker_id, victim)
            # nothing may be evicted: the work can never run here
            head = self._queues.head(kind)
            assert head is not None
            self._fail_job(head.job_id, f"{model} does not fit {worker.worker_id}", now_ns)
            return self._next_command(worker, now_ns)
        oom = self._policies.oom
        room = worker.free_bytes(self._profiles.context_bytes)
        window = self._queues.peek(kind, self._policies.batching.window(model, oom.cap(model)))
        if window[0].task_id in self._crashed:
            window = window[:1]  # it was running when a worker died: alone, to isolate it
        else:
            window = [t for t in window if t.task_id not in self._crashed]
        tasks = self._policies.batching.select(model, window, room, oom)
        if not tasks:
            # the head alone is expected not to fit: make room, else try it anyway (OOM
            # handling decides what an actual failure means)
            victim = self._policies.residency.victim(worker, model, self._next_use)
            if victim is not None:
                return Evict(worker.worker_id, victim)
            tasks = window[:1]
        self._queues.take(kind, tasks)
        self._room[worker.worker_id] = room
        worker.last_used_ns[model] = now_ns
        self._emit(
            Ev.BATCH_START,
            now_ns,
            worker=worker.worker_id,
            model=str(model),
            size=len(tasks),
            room_bytes=room,
        )
        return Run(worker.worker_id, model, tuple(tasks))

    def _next_kind(self, worker: WorkerState) -> TaskKind | None:
        """The ordering's choice among the kinds with work that the worker may run."""
        heads = {
            k: key
            for k in self._queues.kinds()
            if k in worker.kinds and (key := self._queues.head_key(k)) is not None
        }
        if not heads:
            return None
        switch = {
            k: 0 if self._use[k] in worker.resident else self._profiles[self._use[k]].load_ns
            for k in heads
        }
        return self._policies.ordering.choose(heads, switch)

    def _next_use(self, model: ModelKey) -> tuple[int, ...] | None:
        """When ``model`` is next needed: its kind's queue head, else the earliest queued or
        running task of a kind seen to create its kind (that work comes after it)."""
        kind = model.kind
        if (key := self._queues.head_key(kind)) is not None:
            return key
        parents = {p for p, c in self._stats.edges() if c is kind}
        keys = [k for p in parents if (k := self._queues.head_key(p)) is not None]
        for w in self._workers.values():
            if isinstance(w.running, Run) and w.running.model.kind in parents:
                keys += [self._order_key(t) for t in w.running.tasks
                         if t.task_id in self._page_of_task]  # fmt: skip
        return min(keys, default=None)

    def _fits(self, worker: WorkerState, model: ModelKey) -> bool:
        return self._profiles[model].weights_bytes <= worker.free_bytes(
            self._profiles.context_bytes
        )

    # --- placement ----------------------------------------------------------------------

    def _place(self, kinds: Mapping[WorkerId, frozenset[TaskKind]], now_ns: int) -> None:
        changed = {w: k for w, k in kinds.items() if self._workers[w].kinds != k}
        if not changed:
            return
        for w, k in changed.items():
            self._workers[w].kinds = k
        self._emit(
            Ev.PLACEMENT,
            now_ns,
            workers={w: sorted(self._workers[w].kinds) for w in sorted(self._workers)},
        )

    def report(self, node: str, now_ns: int) -> NodeReport:
        """The node's state for the dispatcher (02-architecture §2.6)."""
        workers = tuple(
            WorkerReport(
                worker=str(w.worker_id),
                alive=w.alive,
                kinds=tuple(sorted(str(k) for k in w.kinds)),
                resident=tuple(sorted(str(m) for m in w.resident)),
                free_bytes=w.free_bytes(self._profiles.context_bytes),
            )
            for w in self._workers.values()
        )
        jobs = tuple(
            JobReport(str(s.job.job_id), s.job.deadline_ns, len(s.pages_left))
            for s in self._jobs.values()
        )
        resident = {m for w in self._workers.values() if w.alive for m in w.resident}
        heads = [self._use[k] for k in self._workflow.head_kinds]
        cold = sum(self._profiles[m].load_ns for m in heads if m not in resident)
        return NodeReport(
            node=node,
            ts_ns=now_ns,
            workers=workers,
            jobs=jobs,
            page_gpu_ns=self._stats.page_ns,
            queued_ns=sum(self._demand(self._pending()).values()),
            cold_ns=cold,
        )

    def _pending(self) -> dict[TaskKind, int]:
        """Queued and running tasks per kind."""
        running: Counter[TaskKind] = Counter()
        for w in self._workers.values():
            if isinstance(w.running, Run):
                running[w.running.model.kind] += len(w.running.tasks)
        return {k: self._queues.count(k) + running[k] for k in self._workflow.kinds}

    def _placement_view(self, now_ns: int) -> PlacementView:
        kinds = self._workflow.kinds
        pending = self._pending()
        stats = self._stats
        measured = frozenset(k for k in kinds if stats.measured(k))
        autoregressive = frozenset(
            k for k in kinds if self._profiles[self._use[k]].spec.autoregressive
        )
        long_batch = frozenset(
            k
            for k in kinds
            if (stats.batch_ns[k] > LONG_BATCH_NS if k in measured else k in autoregressive)
        )
        return PlacementView(
            now_ns=now_ns,
            current={w.worker_id: w.kinds for w in self._workers.values() if w.alive},
            kinds=kinds,
            head_kinds=self._workflow.head_kinds,
            autoregressive=autoregressive,
            long_batch=long_batch,
            measured=measured,
            has_work=frozenset(k for k, n in pending.items() if n),
            demand_ns=self._demand(pending),
            fits={w: k for w, k in self._fit_kinds.items() if self._workers[w].alive},
        )

    def _demand(self, pending: Mapping[TaskKind, int]) -> dict[TaskKind, float]:
        """GPU time of queued and running tasks plus those their parents will create (by
        learned fan-out), per kind; time per task as measured, else from the profile."""
        stats = self._stats
        edges = stats.edges()
        expected: dict[TaskKind, float] = {}

        def tasks(kind: TaskKind, depth: int = 0) -> float:
            if kind not in expected:
                parents = [p for p, c in edges if c is kind and p is not kind]
                future = sum(tasks(p, depth + 1) * stats.fanout(p, kind) for p in parents)
                expected[kind] = pending.get(kind, 0) + (future if depth < len(pending) else 0)
            return expected[kind]

        def per_task(kind: TaskKind) -> float:
            if kind in stats.task_ns:
                return stats.task_ns[kind]
            profile = self._profiles[self._use[kind]]
            return float(profile.run_ns(1, 0))

        return {k: tasks(k) * per_task(k) for k in self._workflow.kinds}

    # --- results ------------------------------------------------------------------------

    def _run_done(self, worker: WorkerState, result: RunDone, now_ns: int) -> None:
        extra: dict[str, object] = {}
        if self._profiles[result.model].spec.autoregressive:
            # per input: size, hints and output length (data for output-length models)
            items = []
            for task_id, output in result.outputs.items():
                page = self._page_of(task_id)
                if page is not None:
                    task = page.tasks[task_id]
                    items.append([task.width, task.height, dict(task.hints), output.output_tokens])
            extra["items"] = items
        self._emit(
            Ev.BATCH_DONE,
            now_ns,
            worker=worker.worker_id,
            model=str(result.model),
            size=len(result.outputs),
            wall_ns=result.timing.wall_ns,
            compute_ns=result.timing.compute_ns,
            peak_bytes=result.peak_bytes,
            reserved_peak_bytes=result.reserved_peak_bytes,
            max_out=max(o.output_tokens for o in result.outputs.values()),
            **extra,
        )
        self._policies.oom.batch_done(result.model, len(result.outputs))
        self._stats.record_batch(result.model.kind, len(result.outputs), result.timing.wall_ns)
        for task_id, output in result.outputs.items():
            page = self._page_of(task_id)
            if page is None:
                continue  # its job failed while the batch ran
            task = page.tasks[task_id]
            page.outputs[task_id] = output
            page.gpu_ns += result.timing.wall_ns / len(result.outputs)
            page.outstanding -= 1
            children = self._workflow.children(task, output, self._new_id)
            self._stats.record_children(task.kind, (c.kind for c in children))
            self._enqueue(children)
            if page.outstanding == 0:
                self._ready.append(PageOutputs(page.page, dict(page.tasks), dict(page.outputs)))

    def _run_oom(self, worker: WorkerState, result: RunOom, now_ns: int) -> None:
        """A batch is requeued with a smaller cap; an input alone is retried or fails its job,
        as the OOM handling decides (§3.7)."""
        room = self._room.pop(worker.worker_id, 0)
        self._emit(
            Ev.OOM,
            now_ns,
            worker=worker.worker_id,
            model=str(result.model),
            size=len(result.tasks),
            room_bytes=room,
        )
        oom = self._policies.oom
        if len(result.tasks) > 1:
            oom.batch_failed(result.model, result.tasks, room)
            self._requeue(result.tasks)
            return
        task = result.tasks[0]
        if task.job_id not in self._jobs:
            return
        empty_room = (
            worker.budget_bytes
            - self._profiles.context_bytes
            - self._profiles[result.model].weights_bytes
        )
        if oom.input_failed(task.task_id, room, empty_room):
            self._fail_job(task.job_id, f"{task.task_id} does not fit {worker.worker_id}", now_ns)
        else:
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
        self._stats.record_page(page.gpu_ns)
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
                self._crashed.discard(task_id)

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
    def running(self) -> bool:
        """Some worker is running a command."""
        return any(w.running is not None for w in self._workers.values())

    def describe(self) -> dict[str, object]:
        """A summary of the state, for a stalled run's error report."""
        return {
            "queued": {str(k): self._queues.count(k) for k in sorted(self._workflow.kinds)},
            "workers": {
                str(w.worker_id): {
                    "alive": w.alive,
                    "kinds": sorted(str(k) for k in w.kinds),
                    "resident": sorted(str(m) for m in w.resident),
                    "running": repr(w.running)[:200],
                }
                for w in self._workers.values()
            },
            "jobs": {str(j): len(s.pages_left) for j, s in self._jobs.items()},
            "ready_pages": len(self._ready),
        }

    @property
    def can_progress(self) -> bool:
        """Some worker is alive (work left with none alive can never finish)."""
        return any(w.alive for w in self._workers.values())

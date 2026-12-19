"""The planner: events in, commands out (03-design §3.1). Pure: no clock, no I/O.

The node feeds it jobs and worker results with their timestamps and sends the commands
``step`` returns. A page whose tasks have all finished is *ready*: the node collects it with
``take_ready`` and has it assembled, then either ``complete_page`` (done) or ``extend_page``
(assembly needs more tasks; the page becomes ready again once they finish). Events for the
log are collected with ``take_events``.

Jobs, pages and queues are kept by the :class:`JobBook`, worker kinds by the
:class:`Coverage`; the planner itself decides what each idle worker does next.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from schedocr.core.commands import (
    Command,
    Evict,
    Evicted,
    Load,
    Loaded,
    LoadOom,
    Result,
    Run,
    RunDone,
    RunOom,
    WorkerDied,
)
from schedocr.core.errors import ConfigError
from schedocr.core.events import Ev, Event
from schedocr.core.ids import JobId, PageId, TaskId, WorkerId
from schedocr.core.jobs import Job
from schedocr.core.kinds import ModelKey, TaskKind
from schedocr.core.profile import ProfileSet
from schedocr.planner.coverage import Coverage
from schedocr.planner.jobs import JobBook
from schedocr.planner.placement import PlacementView
from schedocr.planner.policies import Policies
from schedocr.planner.state import OrderKey, WorkerState
from schedocr.planner.stats import KindStats
from schedocr.workflow.base import PageOutputs, TaskRequest, Workflow


@dataclass(frozen=True, slots=True)
class WorkerSpec:
    worker_id: WorkerId
    budget_bytes: int
    overhead_bytes: int  # held outside the runtime's allocator (CUDA context, growth)

    def __post_init__(self) -> None:
        if not 0 <= self.overhead_bytes < self.budget_bytes:
            raise ConfigError(
                f"{self.worker_id}: overhead {self.overhead_bytes} B does not fit the budget "
                f"of {self.budget_bytes} B"
            )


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
            raise ConfigError(f"no profiled model for {sorted(missing)}")
        self._workflow = workflow
        self._profiles = profiles
        self._use = {k: use[k] for k in workflow.kinds}
        self._policies = policies
        self._events: list[Event] = []
        if len({(w.budget_bytes, w.overhead_bytes) for w in workers}) > 1:
            # what the OOM handling learns about an input (its floor, below the most room a
            # worker can give it) then holds on every worker
            raise ConfigError("the workers of a node have one budget and one overhead")
        self._workers = {
            w.worker_id: WorkerState(w.worker_id, w.budget_bytes, w.overhead_bytes, frozenset())
            for w in workers
        }
        for w in self._workers.values():  # every worker can run every kind (03-design §3.10)
            too_big = sorted(
                k for k in workflow.kinds if profiles[self._use[k]].weights_bytes > w.free_bytes()
            )
            if too_big:
                raise ConfigError(f"{w.worker_id}: a budget that fits no model of {too_big}")
            weights = sum(profiles[self._use[k]].weights_bytes for k in workflow.kinds)
            if not policies.residency.evicts and weights > w.free_bytes():
                # all-resident (B0) is defined only for budgets that hold every model
                raise ConfigError(
                    f"{w.worker_id}: residency 'all' needs {weights} bytes for the weights, "
                    f"the budget leaves {w.free_bytes()}"
                )
        self._book = JobBook(workflow, policies.ordering, self._emit, self._forget)
        self._coverage = Coverage(workflow.kinds)
        self._stats = KindStats()
        # Free memory when each worker's current batch was sent (for OOM floors).
        self._room: dict[WorkerId, int] = {}
        # tasks that were running when a worker died: run alone after that; a second death
        # fails their job (02-architecture §2.5)
        self._crashed: set[TaskId] = set()
        # per worker, the free memory at which loading a model ran out of memory: it is
        # loaded there again only with more room; an OOM with the most room the worker can
        # get may be transient and is retried once (§3.7). Forgotten when the model loads
        # there or the worker restarts.
        self._load_floor: dict[tuple[WorkerId, ModelKey], int] = {}
        # the most room at which a load was granted its one more try
        self._tried_at: dict[tuple[WorkerId, ModelKey], int] = {}
        self._place(policies.placement.initial(self._placement_view()), 0)

    # --- inputs -------------------------------------------------------------------------

    def submit(self, job: Job, now_ns: int) -> None:
        """A job arrives: all its pages are registered first, then their root tasks queued."""
        self._book.submit(job, now_ns)

    def on_result(self, result: Result, now_ns: int) -> None:
        worker = self._workers[result.worker]
        command, worker.running = worker.running, None
        match result:
            case Loaded():
                # accounting uses the profiled weights: a reading taken right after a load
                # is unreliable (NVML lags on WSL2); the reported bytes go to the log only
                worker.resident[result.model] = self._profiles[result.model].weights_bytes
                worker.last_used_ns[result.model] = now_ns
                # it loaded: an earlier load OOM here says nothing about the next load
                self._load_floor.pop((worker.worker_id, result.model), None)
                self._tried_at.pop((worker.worker_id, result.model), None)
                self._emit(
                    Ev.LOAD,
                    now_ns,
                    worker=worker.worker_id,
                    model=str(result.model),
                    weights_bytes=result.weights_bytes,
                    time_ns=result.timing.wall_ns,
                )
            case LoadOom():
                self._load_oom(worker, result, now_ns)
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
                self._worker_died(worker, command, result, now_ns)

    def command_dropped(self, worker_id: WorkerId) -> None:
        """The node did not send the worker's command (every task in it belonged to a job
        that failed meanwhile): the worker is idle again."""
        worker = self._workers[worker_id]
        if worker.running is None:
            raise ValueError(f"{worker_id} runs nothing")
        worker.running = None
        self._room.pop(worker_id, None)

    def worker_restarted(self, worker_id: WorkerId, now_ns: int) -> None:
        """The node replaced a dead worker's process: it runs its former kinds again, empty."""
        worker = self._workers[worker_id]
        if worker.alive:
            raise ValueError(f"{worker_id} is alive")
        worker.alive = True
        worker.running = None
        # a new process: what failed to load in the old one says nothing about it
        self._load_floor = {k: v for k, v in self._load_floor.items() if k[0] != worker_id}
        self._tried_at = {k: v for k, v in self._tried_at.items() if k[0] != worker_id}
        self._emit(Ev.WORKER_RESTARTED, now_ns, worker=worker_id)
        self._place(self._coverage.restarted(worker_id, self._workers), now_ns)

    # --- assembly -----------------------------------------------------------------------

    def take_ready(self) -> list[PageOutputs]:
        """Pages whose tasks have all finished, to assemble (each once per time ready)."""
        return self._book.take_ready()

    def extend_page(self, page_id: PageId, requests: Sequence[TaskRequest]) -> None:
        """Assembly of a ready page needs more tasks: queue them on the page."""
        self._book.extend_page(page_id, requests)

    def complete_page(self, page_id: PageId, now_ns: int) -> None:
        """The ready page is assembled: it is done."""
        self._book.complete_page(page_id, now_ns)

    def fail_job(self, job_id: JobId, reason: str, now_ns: int) -> None:
        """Give up on a job (e.g. its assembly failed); a job already gone is ignored."""
        self._book.fail(job_id, reason, now_ns)

    # --- decisions ----------------------------------------------------------------------

    def step(self, now_ns: int) -> list[Command]:
        """One command for each idle worker that has something to do."""
        self._place(self._coverage.cover(self._workers), now_ns)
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
        command = self._tidy(worker)
        # a loop, not recursion: a backlog may fail many jobs in one step
        while command is None and (kind := self._next_kind(worker)) is not None:
            model = self._use[kind]
            if model in worker.resident:
                return self._run(worker, kind, model, now_ns)
            command = self._make_way(worker, model)
            if command is None:
                # nothing may be evicted, or it cannot load even then: it can never run here
                head = self._book.head(kind)
                assert head is not None
                self._book.fail(head.job_id, f"{model} does not fit {worker.worker_id}", now_ns)
        return command

    def _tidy(self, worker: WorkerState) -> Command | None:
        """Evict a model whose kind moved to other workers; load what the residency loads
        before any work."""
        for model in sorted(worker.resident):
            if model.kind not in worker.kinds:
                return Evict(worker.worker_id, model)
        for model in self._policies.residency.preload(worker, self._models_of(worker)):
            if self._fits(worker, model):
                return Load(worker.worker_id, model)
        return None

    def _make_way(self, worker: WorkerState, model: ModelKey) -> Load | Evict | None:
        """Load ``model``, or evict to make room for it; None: it cannot load here."""
        if self._fits(worker, model):
            return Load(worker.worker_id, model)
        if self._cannot_load(worker, model):  # evicting would not help
            return None
        victim = self._policies.residency.victim(worker, model, self._next_use)
        return None if victim is None else Evict(worker.worker_id, victim)

    def _run(self, worker: WorkerState, kind: TaskKind, model: ModelKey, now_ns: int) -> Command:
        """A batch of the kind's queue for the resident ``model``, or an eviction to make room
        for its head."""
        oom = self._policies.oom
        room = worker.free_bytes()
        window = self._book.peek(kind, self._policies.batching.window(model, oom.cap(model)))
        if window[0].task_id in self._crashed:
            window = window[:1]  # it was running when a worker died: alone, to isolate it
        else:
            window = [t for t in window if t.task_id not in self._crashed]
        tasks = self._policies.batching.select(model, window, room, oom)
        if not tasks or oom.floor(window[0].task_id) >= room:
            # the head alone is expected not to fit (by the batching's estimate, or because
            # it already ran out of memory with this much room, whatever the batching): make
            # room, else try it alone anyway (OOM handling decides what a failure means;
            # every batching runs a head with a floor alone)
            victim = self._policies.residency.victim(worker, model, self._next_use)
            if victim is not None:
                return Evict(worker.worker_id, victim)
            tasks = tasks or window[:1]
        self._book.take(kind, tasks)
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
            for k in self._book.kinds_ready()
            if k in worker.kinds
            and not self._left_to_others(worker, k)
            and (key := self._book.head_key(k)) is not None
        }
        if not heads:
            return None
        switch = {
            k: 0 if self._use[k] in worker.resident else self._profiles[self._use[k]].load_ns
            for k in heads
        }
        return self._policies.ordering.choose(heads, switch)

    def _next_use(self, model: ModelKey) -> OrderKey | None:
        """When ``model`` is next needed: its kind's queue head, else the earliest queued or
        running task of a kind seen to create its kind (that work comes after it)."""
        kind = model.kind
        if (key := self._book.head_key(kind)) is not None:
            return key
        parents = self._stats.parents_of(kind)
        keys = [k for p in parents if (k := self._book.head_key(p)) is not None]
        for w in self._workers.values():
            if isinstance(w.running, Run) and w.running.model.kind in parents:
                keys += [self._book.order_key(t) for t in w.running.tasks
                         if self._book.live(t.task_id)]  # fmt: skip
        return min(keys, default=None)

    def _most_room(self, worker: WorkerState, weights_bytes: int = 0) -> int:
        """The most free memory the worker can ever give a load (or, with the resident model's
        ``weights_bytes``, a batch of it): all of it once every other model is evicted, or, if
        nothing is ever evicted (residency ``all``), what is free now."""
        if self._policies.residency.evicts:
            return worker.room_with_only(weights_bytes)
        return worker.free_bytes()

    def _cannot_load(self, worker: WorkerState, model: ModelKey) -> bool:
        """Loading ``model`` ran out of memory twice with the most room the worker can get."""
        return self._load_floor.get((worker.worker_id, model), -1) >= self._most_room(worker)

    def _left_to_others(self, worker: WorkerState, kind: TaskKind) -> bool:
        """The kind's model cannot load here, but another live worker of the kind may load
        it: the work waits for that worker instead of failing here."""
        model = self._use[kind]
        if not self._cannot_load(worker, model):
            return False
        return any(
            w is not worker and w.alive and kind in w.kinds and not self._cannot_load(w, model)
            for w in self._workers.values()
        )

    def _fits(self, worker: WorkerState, model: ModelKey) -> bool:
        free = worker.free_bytes()
        floor = self._load_floor.get((worker.worker_id, model), -1)
        return self._profiles[model].weights_bytes <= free and free > floor

    def _models_of(self, worker: WorkerState) -> list[ModelKey]:
        return [self._use[k] for k in sorted(worker.kinds)]

    def _place(self, kinds: Mapping[WorkerId, frozenset[TaskKind]], now_ns: int) -> None:
        """Set these workers' kinds; a change is a ``placement`` event."""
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

    def _placement_view(self) -> PlacementView:
        kinds = self._workflow.kinds
        return PlacementView(
            workers=frozenset(self._workers),
            kinds=kinds,
            head_kinds=self._workflow.head_kinds,
            autoregressive=frozenset(
                k for k in kinds if self._profiles[self._use[k]].spec.autoregressive
            ),
        )

    # --- results ------------------------------------------------------------------------

    def _run_done(self, worker: WorkerState, result: RunDone, now_ns: int) -> None:
        self._room.pop(worker.worker_id, None)
        self._emit(
            Ev.BATCH_DONE,
            now_ns,
            worker=worker.worker_id,
            model=str(result.model),
            size=len(result.outputs),
            wall_ns=result.timing.wall_ns,
            compute_ns=result.timing.compute_ns,
            input_ns=result.timing.input_ns,
            peak_bytes=result.peak_bytes,
            reserved_peak_bytes=result.reserved_peak_bytes,
            max_out=max(o.output_tokens for o in result.outputs.values()),
        )
        self._policies.oom.batch_done(result.model, len(result.outputs))
        for task_id, output in result.outputs.items():
            done = self._book.task_done(task_id, output)
            if done is not None:  # else its job failed while the batch ran
                task, children = done
                self._stats.record_children(task.kind, (c.kind for c in children))

    def _run_oom(self, worker: WorkerState, result: RunOom, now_ns: int) -> None:
        """A batch is requeued with a smaller cap; an input alone is retried or fails its job,
        as the OOM handling decides (§3.7)."""
        room = self._room.pop(worker.worker_id)  # set when its Run was sent
        self._emit(
            Ev.OOM,
            now_ns,
            worker=worker.worker_id,
            model=str(result.model),
            size=len(result.tasks),
            room_bytes=room,
        )
        oom = self._policies.oom
        most_room = self._most_room(worker, self._profiles[result.model].weights_bytes)
        if len(result.tasks) > 1:
            oom.batch_failed(result.model, result.tasks, room, most_room)
            self._book.requeue(result.tasks)
            return
        task = result.tasks[0]
        if not self._book.live(task.task_id):
            return  # its job failed meanwhile: nothing to retry, no floor to learn
        if oom.input_failed(task.task_id, room, most_room):
            self._book.fail(task.job_id, f"{task.task_id} does not fit {worker.worker_id}", now_ns)
        else:
            self._book.requeue(result.tasks)

    def _load_oom(self, worker: WorkerState, result: LoadOom, now_ns: int) -> None:
        """Loading needs more room than the worker had: the model is loaded there again only
        with more free memory. At the most room the worker can ever have for it the OOM may
        be transient: it is tried once more; a second such OOM means the model cannot load
        on this worker (§3.7)."""
        room = worker.free_bytes()
        key = (worker.worker_id, result.model)
        if room < self._most_room(worker):
            self._load_floor[key] = room  # a load is sent only above its floor: never lower
        elif self._tried_at.get(key, -1) >= room:
            self._load_floor[key] = room
        else:
            self._tried_at[key] = room  # once more; again if the most room grows later
        self._emit(
            Ev.OOM, now_ns, worker=worker.worker_id, model=str(result.model), size=0,
            room_bytes=room,
        )  # fmt: skip

    def _worker_died(
        self, worker: WorkerState, command: Command | None, died: WorkerDied, now_ns: int
    ) -> None:
        worker.alive = False
        worker.resident.clear()
        worker.last_used_ns.clear()
        self._room.pop(worker.worker_id, None)
        self._emit(Ev.WORKER_DIED, now_ns, worker=worker.worker_id, reason=died.reason)
        if isinstance(command, Run):
            again = []
            for task in command.tasks:
                if not self._book.live(task.task_id):
                    continue  # its job already failed
                if not died.sent:
                    again.append(task)  # it never reached the worker: not a suspect
                elif task.task_id in self._crashed:
                    self._book.fail(
                        task.job_id, f"task {task.task_id} crashed a worker twice", now_ns
                    )
                else:
                    self._crashed.add(task.task_id)
                    again.append(task)
            self._book.requeue(again)
        self._place(self._coverage.cover(self._workers), now_ns)

    def _forget(self, tasks: Iterable[TaskId]) -> None:
        """Tasks of a page that left the book: drop what the planner kept about them."""
        tasks = list(tasks)
        self._crashed.difference_update(tasks)
        self._policies.oom.forget(tasks)

    def _emit(self, ev: Ev, now_ns: int, **fields: object) -> None:
        self._events.append(Event(ev, now_ns, fields))

    # --- outputs ------------------------------------------------------------------------

    def take_events(self) -> list[Event]:
        events, self._events = self._events, []
        return events

    @property
    def idle(self) -> bool:
        """No job in flight and no command running."""
        return self._book.empty and not self.running

    @property
    def running(self) -> bool:
        """Some worker is running a command."""
        return any(w.running is not None for w in self._workers.values())

    @property
    def can_progress(self) -> bool:
        """Some worker is alive (work left with none alive can never finish)."""
        return any(w.alive for w in self._workers.values())

    def queued(self) -> dict[TaskKind, int]:
        """Tasks waiting to run, per kind."""
        return {k: self._book.queued(k) for k in sorted(self._workflow.kinds)}

    def describe(self) -> dict[str, object]:
        """A summary of the state, for a stalled run's error report."""
        return {
            "queued": {str(k): n for k, n in self.queued().items()},
            "workers": {
                str(w.worker_id): {
                    "alive": w.alive,
                    "kinds": sorted(str(k) for k in w.kinds),
                    "resident": sorted(str(m) for m in w.resident),
                    "running": repr(w.running)[:200],
                    "load_floors": {
                        str(m): floor
                        for (wid, m), floor in self._load_floor.items()
                        if wid == w.worker_id
                    },
                }
                for w in self._workers.values()
            },
            **self._book.describe(),
        }

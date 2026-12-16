"""Policy switches (03-design §3.14). Each switch is a small strategy; the planner composes
one of each. Baselines and the full planner are named combinations of switches
(04-experiments §4.3)."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Protocol, TypeVar

from schedocr.core.ids import TaskId
from schedocr.core.jobs import Job, Page, Task
from schedocr.core.kinds import ModelKey, TaskKind
from schedocr.core.profile import ModelProfile, ProfileSet
from schedocr.planner.admission import ADMISSIONS, Admission
from schedocr.planner.placement import PLACEMENTS, Placement
from schedocr.planner.state import OrderKey, WorkerState

T = TypeVar("T")
# The order key of the next task that needs a model; None: no known need.
NextUse = Callable[[ModelKey], OrderKey | None]
Heads = Mapping[TaskKind, OrderKey]


# --- ordering --------------------------------------------------------------------------


class Ordering(Protocol):
    def key(self, task: Task, job: Job, page: Page) -> OrderKey:
        """The order of ready tasks within a kind."""
        ...

    def choose(self, heads: Heads, switch_ns: Mapping[TaskKind, int]) -> TaskKind:
        """The kind an idle worker runs next, from the head keys of the kinds it may run and
        what switching to each costs (0 when its model is resident, else its load time)."""
        ...


class Fifo:
    """Jobs in arrival order, page by page within a job, tasks in creation order within a
    page (so a page's crops come before the next page's layout)."""

    def key(self, task: Task, job: Job, page: Page) -> OrderKey:
        return (job.arrival_ns, page.index, task.task_id)

    def choose(self, heads: Heads, switch_ns: Mapping[TaskKind, int]) -> TaskKind:
        return min(heads, key=lambda k: heads[k])


class Edf:
    """Earliest deadline first (§3.4); between kinds, a resident model wins over a model to
    load when its head's deadline is within that load time of the earliest."""

    def key(self, task: Task, job: Job, page: Page) -> OrderKey:
        return (job.deadline_ns, job.arrival_ns, page.index, task.task_id)

    def choose(self, heads: Heads, switch_ns: Mapping[TaskKind, int]) -> TaskKind:
        best = min(heads, key=lambda k: heads[k])
        if switch_ns[best] == 0:
            return best
        horizon = heads[best][0] + switch_ns[best]
        resident = [k for k in heads if switch_ns[k] == 0 and heads[k][0] <= horizon]
        return min(resident, key=lambda k: heads[k]) if resident else best


# --- out-of-memory handling ------------------------------------------------------------


class OomHandling(Protocol):
    def cap(self, model: ModelKey) -> int | None:
        """Largest batch allowed for ``model`` after OOMs; None: no limit."""
        ...

    def floor(self, task: TaskId) -> int:
        """Free memory known to be too little for this input alone (0: none known)."""
        ...

    def scale(self, model: ModelKey) -> float:
        """Factor on the profile's activation estimate, learned from OOMs (1: none)."""
        ...

    def batch_done(self, model: ModelKey, n: int) -> None: ...

    def batch_failed(self, model: ModelKey, tasks: Sequence[Task], room: int) -> None:
        """A batch of several inputs ran out of memory with ``room`` free (it is requeued)."""
        ...

    def input_failed(self, task: TaskId, room: int, empty_room: int) -> bool:
        """One input alone ran out of memory with ``room`` bytes free (``empty_room``: the
        most the worker can ever free for it). True: give up on its job."""
        ...


@dataclass(slots=True)
class BasicOom:
    """The skeleton's handling (B0, B2): halve the batch for the rest of the run; an input
    that fails alone fails its job."""

    caps: dict[ModelKey, int] = field(default_factory=dict)

    def cap(self, model: ModelKey) -> int | None:
        return self.caps.get(model)

    def floor(self, task: TaskId) -> int:
        return 0

    def scale(self, model: ModelKey) -> float:
        return 1.0

    def batch_done(self, model: ModelKey, n: int) -> None:
        pass

    def batch_failed(self, model: ModelKey, tasks: Sequence[Task], room: int) -> None:
        self.caps[model] = max(1, len(tasks) // 2)

    def input_failed(self, task: TaskId, room: int, empty_room: int) -> bool:
        return True


FLOOR_GROWTH = 1.25
SCALE_MARGIN = 1.1  # a batch that failed with room r is next estimated at 1.1 x r


@dataclass(slots=True)
class RecoverOom:
    """§3.7: the batch cap halves on OOM and grows back by one per success at the cap, never
    again to a size that failed. A failed batch also scales up the model's activation
    estimate so that it would not have been chosen (activations of decoders grow with
    their outputs, which the profile does not see). An input that fails alone gets a
    memory floor (the room it failed with, grown x1.25 on repeat, capped below an empty
    worker's room) and is retried. An OOM with all the room
    the worker can give may be transient (the worker frees its cache after an OOM): the
    input is retried once more at that room, and its job fails on a second such OOM."""

    profiles: ProfileSet
    caps: dict[ModelKey, int] = field(default_factory=dict)
    ceilings: dict[ModelKey, int] = field(default_factory=dict)  # below the smallest failure
    scales: dict[ModelKey, float] = field(default_factory=dict)
    floors: dict[TaskId, int] = field(default_factory=dict)
    failed_full: set[TaskId] = field(default_factory=set)

    def cap(self, model: ModelKey) -> int | None:
        return self.caps.get(model)

    def floor(self, task: TaskId) -> int:
        return self.floors.get(task, 0)

    def scale(self, model: ModelKey) -> float:
        return self.scales.get(model, 1.0)

    def batch_done(self, model: ModelKey, n: int) -> None:
        cap = self.caps.get(model)
        if cap is not None and n >= cap:
            ceiling = self.ceilings.get(model, self.profiles[model].spec.max_batch)
            self.caps[model] = min(cap + 1, ceiling)

    def batch_failed(self, model: ModelKey, tasks: Sequence[Task], room: int) -> None:
        n = len(tasks)
        self.ceilings[model] = min(self.ceilings.get(model, n), n - 1)
        self.caps[model] = max(1, n // 2)
        profile = self.profiles[model]
        px = profile.spec.resize.batch_px([(t.width, t.height) for t in tasks])
        estimate = profile.activation_bytes(n, px)
        if estimate > 0:
            self.scales[model] = max(self.scale(model), SCALE_MARGIN * room / estimate)

    def input_failed(self, task: TaskId, room: int, empty_room: int) -> bool:
        if room >= empty_room:
            if task in self.failed_full:
                return True
            self.failed_full.add(task)
        known = self.floors.get(task)
        grown = room if known is None else max(room, math.ceil(known * FLOOR_GROWTH))
        self.floors[task] = min(grown, empty_room - 1)
        return False


# --- batching --------------------------------------------------------------------------


class Batching(Protocol):
    def window(self, model: ModelKey, cap: int | None) -> int:
        """How many tasks from the front of the queue ``select`` looks at."""
        ...

    def select(
        self, model: ModelKey, candidates: Sequence[Task], room: int, oom: OomHandling
    ) -> list[Task]:
        """The batch to run, always led by ``candidates[0]`` (the head); empty when the head
        alone is not expected to fit in ``room`` free bytes."""
        ...


def _limit(profile: ModelProfile, cap: int | None) -> int:
    return profile.spec.max_batch if cap is None else min(cap, profile.spec.max_batch)


@dataclass(frozen=True, slots=True)
class FixedBatch:
    """The profile's batch size in queue order, whatever the free memory (B0, B2)."""

    profiles: ProfileSet

    def window(self, model: ModelKey, cap: int | None) -> int:
        return _limit(self.profiles[model], cap)

    def select(
        self, model: ModelKey, candidates: Sequence[Task], room: int, oom: OomHandling
    ) -> list[Task]:
        return list(candidates[: self.window(model, oom.cap(model))])


WINDOW_BATCHES = 4  # memory-aware batching chooses mates among this many batches' worth


@dataclass(frozen=True, slots=True)
class MemoryAwareBatch:
    """§3.5: mates of similar size to the head, from a window at the front of the queue (so
    the order is barely bent), as many as fit the free memory by the cost model. With
    ``by_length`` (§3.8), mates of a model with an output-length model are those of similar
    predicted output length instead: a decoder's batch lasts as long as its longest output."""

    profiles: ProfileSet
    by_length: bool = False

    def window(self, model: ModelKey, cap: int | None) -> int:
        return WINDOW_BATCHES * _limit(self.profiles[model], cap)

    def select(
        self, model: ModelKey, candidates: Sequence[Task], room: int, oom: OomHandling
    ) -> list[Task]:
        profile = self.profiles[model]
        resize = profile.spec.resize

        def need(batch: Sequence[Task]) -> int:
            px = resize.batch_px([(t.width, t.height) for t in batch])
            estimate = math.ceil(profile.activation_bytes(len(batch), px) * oom.scale(model))
            floors = [oom.floor(t.task_id) for t in batch]
            return max(estimate, max(floors) + 1) if any(floors) else estimate

        output = profile.output if self.by_length else None

        def likeness(t: Task) -> float:
            if output is not None:
                return math.log(output.predict(t.width, t.height, t.hints))
            w, h = resize.resized(t.width, t.height)
            return float(w * h)

        head = candidates[0]
        if need([head]) > room:
            return []
        target = likeness(head)
        position = {t.task_id: i for i, t in enumerate(candidates)}
        mates = sorted(
            candidates[1:], key=lambda t: (abs(likeness(t) - target), position[t.task_id])
        )
        batch = [head]
        limit = _limit(profile, oom.cap(model))
        for mate in mates:
            if len(batch) >= limit:
                break
            # an input with a floor runs alone
            if not oom.floor(mate.task_id) and need([*batch, mate]) <= room:
                batch.append(mate)
        if oom.floor(head.task_id):
            return [head]
        return batch


# --- residency -------------------------------------------------------------------------


class Residency(Protocol):
    def preload(self, worker: WorkerState, models: Mapping[ModelKey, int]) -> list[ModelKey]:
        """Models to load before any work (B0 loads everything); ``models``: model → weights."""
        ...

    def victim(self, worker: WorkerState, keep: ModelKey, next_use: NextUse) -> ModelKey | None:
        """The resident model to evict to make room for ``keep``; None: nothing may go."""
        ...


class AllResident:
    """Every model the worker may run is loaded up front and never evicted (B0)."""

    def preload(self, worker: WorkerState, models: Mapping[ModelKey, int]) -> list[ModelKey]:
        return sorted(m for m in models if m.kind in worker.kinds and m not in worker.resident)

    def victim(self, worker: WorkerState, keep: ModelKey, next_use: NextUse) -> ModelKey | None:
        return None


class Lru:
    """Load on demand; evict the least recently used model (B2)."""

    def preload(self, worker: WorkerState, models: Mapping[ModelKey, int]) -> list[ModelKey]:
        return []

    def victim(self, worker: WorkerState, keep: ModelKey, next_use: NextUse) -> ModelKey | None:
        others = [m for m in worker.resident if m != keep]
        return min(others, key=lambda m: (worker.last_used_ns.get(m, -1), m), default=None)


class Lookahead:
    """Load on demand; evict the model needed furthest in the future (§3.6): one with no
    known need first, then the one whose next task comes last in the ordering; ties go to
    the larger model."""

    def preload(self, worker: WorkerState, models: Mapping[ModelKey, int]) -> list[ModelKey]:
        return []

    def victim(self, worker: WorkerState, keep: ModelKey, next_use: NextUse) -> ModelKey | None:
        others = [m for m in worker.resident if m != keep]

        def furthest(m: ModelKey) -> tuple[bool, OrderKey, int, str]:
            use = next_use(m)
            return (use is None, use or (), worker.resident[m], str(m))

        return max(others, key=furthest, default=None)


# --- composition -----------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Policies:
    ordering: Ordering
    batching: Batching
    residency: Residency
    oom: OomHandling
    placement: Placement
    admission: Admission


ORDERINGS: dict[str, Callable[[ProfileSet], Ordering]] = {
    "fifo": lambda _: Fifo(),
    "edf": lambda _: Edf(),
}
BATCHINGS: dict[str, Callable[[ProfileSet], Batching]] = {
    "fixed": FixedBatch,
    "memory": MemoryAwareBatch,
    "length": lambda p: MemoryAwareBatch(p, by_length=True),
}
RESIDENCIES: dict[str, Callable[[ProfileSet], Residency]] = {
    "all": lambda _: AllResident(),
    "lru": lambda _: Lru(),
    "lookahead": lambda _: Lookahead(),
}
OOMS: dict[str, Callable[[ProfileSet], OomHandling]] = {
    "basic": lambda _: BasicOom(),
    "recover": RecoverOom,
}
SWITCHES = ("order", "batch", "residency", "oom", "placement", "admission")
# Named combinations (04-experiments §4.3).
_SIMPLE = {
    "order": "fifo",
    "batch": "fixed",
    "residency": "lru",
    "oom": "basic",
    "placement": "shared",
    "admission": "off",
}
_FULL = {
    "order": "edf",
    "batch": "memory",
    "residency": "lookahead",
    "oom": "recover",
    "placement": "auto",
    "admission": "off",
}
BASELINES: dict[str, dict[str, str]] = {
    "B0": {**_SIMPLE, "residency": "all"},
    "B2": _SIMPLE,
    "P": _FULL,
    "P+admission": {**_FULL, "admission": "late"},
    "P+length": {**_FULL, "batch": "length"},
}


def make_policies(
    profiles: ProfileSet,
    *,
    order: str,
    batch: str,
    residency: str,
    oom: str,
    placement: str,
    admission: str,
) -> Policies:
    """Fresh policies for one run (some learn while it runs)."""
    return Policies(
        _pick(ORDERINGS, order, "order")(profiles),
        _pick(BATCHINGS, batch, "batch")(profiles),
        _pick(RESIDENCIES, residency, "residency")(profiles),
        _pick(OOMS, oom, "oom")(profiles),
        _pick(PLACEMENTS, placement, "placement")(),
        _pick(ADMISSIONS, admission, "admission")(),
    )


def _pick(table: dict[str, T], name: str, switch: str) -> T:
    if name not in table:
        raise ValueError(f"unknown {switch} policy {name!r} (known: {', '.join(table)})")
    return table[name]

"""Policy switches (03-design §3.14). Each switch is a small strategy; the planner composes
one of each. Baselines are named combinations of switches (04-experiments §4.3)."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Protocol, TypeVar

from schedocr.core.jobs import Job, Page, Task
from schedocr.core.kinds import ModelKey
from schedocr.core.profile import ProfileSet
from schedocr.planner.state import OrderKey, WorkerState

T = TypeVar("T")


class Ordering(Protocol):
    """The order of ready tasks; the head of each kind's queue competes for an idle worker."""

    def key(self, task: Task, job: Job, page: Page) -> OrderKey: ...


class Batching(Protocol):
    def size(self, model: ModelKey, worker: WorkerState, ready: int) -> int: ...


class Residency(Protocol):
    def preload(self, worker: WorkerState, models: Mapping[ModelKey, int]) -> list[ModelKey]:
        """Models to load before any work (B0 loads everything); ``models``: model → weights."""
        ...

    def victim(self, worker: WorkerState, keep: ModelKey) -> ModelKey | None:
        """The resident model to evict to make room for ``keep``; None: nothing may go."""
        ...


class Fifo:
    """Jobs in arrival order, page by page within a job, tasks in creation order within a
    page (so a page's crops come before the next page's layout)."""

    def key(self, task: Task, job: Job, page: Page) -> OrderKey:
        return (job.arrival_ns, page.index, task.task_id)


@dataclass(frozen=True, slots=True)
class FixedBatch:
    """The profile's batch size, whatever the free memory (B0, B2)."""

    profiles: ProfileSet

    def size(self, model: ModelKey, worker: WorkerState, ready: int) -> int:
        return min(ready, self.profiles[model].spec.max_batch)


class AllResident:
    """Every model the worker may run is loaded up front and never evicted (B0)."""

    def preload(self, worker: WorkerState, models: Mapping[ModelKey, int]) -> list[ModelKey]:
        return sorted(m for m in models if m.kind in worker.kinds and m not in worker.resident)

    def victim(self, worker: WorkerState, keep: ModelKey) -> ModelKey | None:
        return None


class Lru:
    """Load on demand; evict the least recently used model (B2)."""

    def preload(self, worker: WorkerState, models: Mapping[ModelKey, int]) -> list[ModelKey]:
        return []

    def victim(self, worker: WorkerState, keep: ModelKey) -> ModelKey | None:
        others = [m for m in worker.resident if m != keep]
        return min(others, key=lambda m: (worker.last_used_ns.get(m, -1), m), default=None)


@dataclass(frozen=True, slots=True)
class Policies:
    ordering: Ordering
    batching: Batching
    residency: Residency


ORDERINGS: dict[str, Callable[[ProfileSet], Ordering]] = {"fifo": lambda _: Fifo()}
BATCHINGS: dict[str, Callable[[ProfileSet], Batching]] = {"fixed": FixedBatch}
RESIDENCIES: dict[str, Callable[[ProfileSet], Residency]] = {
    "all": lambda _: AllResident(),
    "lru": lambda _: Lru(),
}
# Named combinations (04-experiments §4.3).
BASELINES: dict[str, dict[str, str]] = {
    "B0": {"order": "fifo", "batch": "fixed", "residency": "all"},
    "B2": {"order": "fifo", "batch": "fixed", "residency": "lru"},
}


def make_policies(profiles: ProfileSet, order: str, batch: str, residency: str) -> Policies:
    return Policies(
        _pick(ORDERINGS, order, "order")(profiles),
        _pick(BATCHINGS, batch, "batch")(profiles),
        _pick(RESIDENCIES, residency, "residency")(profiles),
    )


def _pick(table: dict[str, T], name: str, switch: str) -> T:
    if name not in table:
        raise ValueError(f"unknown {switch} policy {name!r} (known: {', '.join(table)})")
    return table[name]

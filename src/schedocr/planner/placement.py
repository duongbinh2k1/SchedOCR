"""Which kinds each worker may run (03-design §3.10). The planner builds a
:class:`PlacementView` each step; a placement policy answers with new kinds per worker, or
None to keep the current ones."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Protocol

from schedocr.core.ids import WorkerId
from schedocr.core.kinds import TaskKind

Assignment = dict[WorkerId, frozenset[TaskKind]]

LONG_BATCH_NS = 600_000_000  # a kind whose average batch is longer is "long-batch"
CHANGE_EVERY_NS = 5_000_000_000  # at most one change per this long
HOLD_NS = 30_000_000_000  # a kind that changed is left alone this long
GAIN = 0.2  # a change must cut the busiest worker's demand by this much
REDUNDANT_SLACK = 0.1  # a copy goes if the busiest worker's demand grows by at most this


@dataclass(frozen=True, slots=True)
class PlacementView:
    now_ns: int
    current: Mapping[WorkerId, frozenset[TaskKind]]
    kinds: frozenset[TaskKind]
    head_kinds: frozenset[TaskKind]  # every page runs these first
    autoregressive: frozenset[TaskKind]  # declared by their adapters
    long_batch: frozenset[TaskKind]  # autoregressive, or measured long
    measured: frozenset[TaskKind]
    has_work: frozenset[TaskKind]  # queued or running
    demand_ns: Mapping[TaskKind, float]  # expected GPU time of known and anticipated work
    fits: Mapping[WorkerId, frozenset[TaskKind]]  # kinds whose model fits the worker's budget


class Placement(Protocol):
    def initial(self, view: PlacementView) -> Assignment: ...

    def update(self, view: PlacementView) -> Assignment | None: ...


def _shared(view: PlacementView) -> Assignment:
    return {w: view.fits[w] for w in view.current}


class Shared:
    """Every worker runs every kind that fits it."""

    def initial(self, view: PlacementView) -> Assignment:
        return _shared(view)

    def update(self, view: PlacementView) -> Assignment | None:
        return None


class FixedSplit:
    """The first worker runs the kinds whose models are autoregressive decoders (formula,
    table), the others everything else; one worker runs everything."""

    def initial(self, view: PlacementView) -> Assignment:
        workers = sorted(view.current)
        if len(workers) == 1:
            return _shared(view)
        slow = view.autoregressive - view.head_kinds
        out = {workers[0]: slow & view.fits[workers[0]]}
        for w in workers[1:]:
            out[w] = (view.kinds - slow) & view.fits[w]
        return out

    def update(self, view: PlacementView) -> Assignment | None:
        return None


def _conflict(kind: TaskKind, others: frozenset[TaskKind], view: PlacementView) -> bool:
    """Long-batch and head kinds may not share a worker."""
    if kind in view.long_batch:
        return bool(others & view.head_kinds)
    if kind in view.head_kinds:
        return bool(others & view.long_batch)
    return False


def _isolated(a: Assignment, view: PlacementView) -> bool:
    return not any(_conflict(k, kinds - {k}, view) for kinds in a.values() for k in kinds)


def busiest(a: Assignment, view: PlacementView) -> float:
    """The largest demand on one worker, a kind's demand split evenly over its copies."""
    copies = {k: sum(k in kinds for kinds in a.values()) for k in view.kinds}
    loads = [sum(view.demand_ns.get(k, 0.0) / copies[k] for k in kinds) for kinds in a.values()]
    return max(loads, default=0.0)


def target(view: PlacementView) -> Assignment:
    """Longest processing time first: heaviest kind to the least-loaded worker it may share,
    with extra copies for a kind heavier than a fair share (§3.10)."""
    workers = sorted(view.current)
    kinds_of: dict[WorkerId, set[TaskKind]] = {w: set() for w in workers}
    load = dict.fromkeys(workers, 0.0)
    demand = {k: view.demand_ns.get(k, 0.0) for k in view.kinds}
    fair = sum(demand.values()) / len(workers)
    for kind in sorted(view.kinds, key=lambda k: (-demand[k], k)):
        chosen = _workers_for(kind, view, kinds_of, load, demand[kind] / max(fair, 1e-9))
        for w in chosen:
            kinds_of[w].add(kind)
            load[w] += demand[kind] / len(chosen)
    return {w: frozenset(k) for w, k in kinds_of.items()}


def _workers_for(
    kind: TaskKind,
    view: PlacementView,
    kinds_of: Mapping[WorkerId, set[TaskKind]],
    load: Mapping[WorkerId, float],
    shares: float,
) -> list[WorkerId]:
    """Workers for ``kind`` (``shares``: its demand in fair shares): least loaded first,
    one per fair share. A long-batch kind never takes the last worker free of long batches
    while there are head kinds, and goes first to workers that already have one; a head
    kind likewise never takes the last worker free of head kinds while there are long-batch
    kinds, so the two can always be kept apart."""
    if kind in view.long_batch:
        reserve, opposite = bool(view.head_kinds), view.long_batch
    elif kind in view.head_kinds:
        reserve, opposite = bool(view.long_batch & view.kinds), view.head_kinds
    else:
        reserve, opposite = False, frozenset()
    clean = {w for w in kinds_of if not kinds_of[w] & opposite}
    allowed = [w for w in kinds_of if kind in view.fits[w]]
    free = [w for w in allowed if not _conflict(kind, frozenset(kinds_of[w]), view)]
    options = sorted(free or allowed, key=lambda w: (reserve and w in clean, load[w], w))
    chosen: list[WorkerId] = []
    for w in options:
        if chosen and shares <= len(chosen):
            break
        if chosen and reserve and w in clean and len(clean) <= 1:
            continue
        clean.discard(w)
        chosen.append(w)
    return chosen


@dataclass(slots=True)
class Auto:
    """§3.10: shared until every kind is measured or a long-batch kind has work; then the
    LPT target, approached one kind at a time when that pays off (stability rules)."""

    started: bool = False
    last_change_ns: int = -CHANGE_EVERY_NS
    changed_ns: dict[TaskKind, int] = field(default_factory=dict)

    def initial(self, view: PlacementView) -> Assignment:
        return _shared(view)

    def update(self, view: PlacementView) -> Assignment | None:
        if len(view.current) == 1:
            return None
        goal = target(view)
        if not self.started:
            if view.measured >= view.kinds or view.long_batch & view.has_work:
                self.started = True
                return self._apply(view, goal, set(view.kinds))
            return None
        current = dict(view.current)
        if not _isolated(current, view) and _isolated(goal, view):
            return self._apply(view, goal, set(view.kinds))  # e.g. a kind became long-batch
        if view.now_ns - self.last_change_ns < CHANGE_EVERY_NS:
            return None
        best: tuple[float, Assignment, TaskKind] | None = None
        before = busiest(current, view)
        for w in current:
            for kind in (goal[w] ^ current[w]) - self._held(view.now_ns):
                moved = dict(current)
                adding = kind in goal[w]
                moved[w] = current[w] | {kind} if adding else current[w] - {kind}
                if not adding and not any(kind in moved[o] for o in moved):
                    continue  # the last copy of a kind stays
                if not _isolated(moved, view):
                    continue
                after = busiest(moved, view)
                pays = (
                    after <= (1 - GAIN) * before
                    if adding
                    else (after <= (1 + REDUNDANT_SLACK) * before)
                )
                if pays and (best is None or after < best[0]):
                    best = (after, moved, kind)
        if best is None:
            return None
        return self._apply(view, best[1], {best[2]})

    def _held(self, now_ns: int) -> set[TaskKind]:
        return {k for k, t in self.changed_ns.items() if now_ns - t < HOLD_NS}

    def _apply(self, view: PlacementView, a: Assignment, kinds: set[TaskKind]) -> Assignment:
        self.last_change_ns = view.now_ns
        for k in kinds:
            self.changed_ns[k] = view.now_ns
        return a


PLACEMENTS: dict[str, Callable[[], Placement]] = {
    "shared": Shared,
    "fixed": FixedSplit,
    "auto": Auto,
}

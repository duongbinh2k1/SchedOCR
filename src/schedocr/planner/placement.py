"""Which kinds each worker may run (03-design §3.10). Placement is decided once, at start;
a dead worker's kinds are covered by the live ones (the planner does that)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

from schedocr.core.ids import WorkerId
from schedocr.core.kinds import TaskKind

Assignment = dict[WorkerId, frozenset[TaskKind]]


@dataclass(frozen=True, slots=True)
class PlacementView:
    workers: frozenset[WorkerId]
    kinds: frozenset[TaskKind]
    head_kinds: frozenset[TaskKind]  # every page runs these first
    autoregressive: frozenset[TaskKind]  # declared by their adapters


class Placement(Protocol):
    def initial(self, view: PlacementView) -> Assignment: ...


class Shared:
    """Every worker runs every kind."""

    def initial(self, view: PlacementView) -> Assignment:
        return dict.fromkeys(view.workers, view.kinds)


class FixedSplit:
    """The first worker runs the kinds whose models are autoregressive decoders (formula,
    table), the others everything else. With one worker, or no such kind, every worker runs
    everything."""

    def initial(self, view: PlacementView) -> Assignment:
        workers = sorted(view.workers)
        slow = view.autoregressive - view.head_kinds
        if len(workers) == 1 or not slow:
            return Shared().initial(view)
        out = {workers[0]: slow}
        for w in workers[1:]:
            out[w] = view.kinds - slow
        return out


PLACEMENTS: dict[str, Callable[[], Placement]] = {
    "shared": Shared,
    "fixed": FixedSplit,
}

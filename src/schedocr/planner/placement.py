"""Which kinds each worker may run (03-design §3.10). Placement is decided once, at start;
a dead worker's kinds are covered by the live ones (the planner does that)."""

from __future__ import annotations

from collections.abc import Callable, Mapping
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
    fits: Mapping[WorkerId, frozenset[TaskKind]]  # kinds whose model fits the worker's budget


class Placement(Protocol):
    def initial(self, view: PlacementView) -> Assignment: ...


class Shared:
    """Every worker runs every kind that fits it."""

    def initial(self, view: PlacementView) -> Assignment:
        return {w: view.fits[w] for w in view.workers}


class FixedSplit:
    """The first worker runs the kinds whose models are autoregressive decoders (formula,
    table), the others everything else; one worker runs everything."""

    def initial(self, view: PlacementView) -> Assignment:
        workers = sorted(view.workers)
        if len(workers) == 1:
            return Shared().initial(view)
        slow = view.autoregressive - view.head_kinds
        out = {workers[0]: slow & view.fits[workers[0]]}
        for w in workers[1:]:
            out[w] = (view.kinds - slow) & view.fits[w]
        return out


PLACEMENTS: dict[str, Callable[[], Placement]] = {
    "shared": Shared,
    "fixed": FixedSplit,
}

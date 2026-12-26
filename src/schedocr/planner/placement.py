"""Which kinds each worker may run (03-design §3.10), decided once, at start."""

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
    autoregressive: frozenset[TaskKind]


class Placement(Protocol):
    def initial(self, view: PlacementView) -> Assignment: ...


class Shared:
    def initial(self, view: PlacementView) -> Assignment:
        return dict.fromkeys(view.workers, view.kinds)


class FixedSplit:
    """The first worker runs the autoregressive kinds (formula, table), the others the rest. With
    one worker, or no such kind, every worker runs everything."""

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

"""Which kinds each worker runs as workers die and come back (03-design §3.10)."""

from __future__ import annotations

from collections.abc import Mapping

from schedocr.core.ids import WorkerId
from schedocr.core.kinds import TaskKind
from schedocr.planner.placement import Assignment
from schedocr.planner.state import WorkerState


class Coverage:
    def __init__(self, kinds: frozenset[TaskKind]) -> None:
        self._kinds = kinds
        # owner (a dead worker) -> taker -> the kinds it took over
        self._covering: dict[WorkerId, dict[WorkerId, frozenset[TaskKind]]] = {}

    def cover(self, workers: Mapping[WorkerId, WorkerState]) -> Assignment:
        """The kinds to change so that every kind has a live worker: one left only on dead workers
        goes to the live worker with the fewest kinds. Empty if none is alive."""
        live = [w for w in workers.values() if w.alive]
        if not live:
            return {}
        covered = frozenset().union(*(w.kinds for w in live))
        new = {w.worker_id: w.kinds for w in live}
        for kind in sorted(self._kinds - covered):
            taker = min(new, key=lambda w: (len(new[w]), w))
            new[taker] = new[taker] | {kind}
            for owner in (w.worker_id for w in workers.values() if kind in w.kinds):
                given = self._covering.setdefault(owner, {})
                given[taker] = given.get(taker, frozenset()) | {kind}
        return {w: k for w, k in new.items() if k != workers[w].kinds}

    def restarted(self, worker: WorkerId, workers: Mapping[WorkerId, WorkerState]) -> Assignment:
        """The takers' kinds once ``worker`` has its former kinds back."""
        given = self._covering.pop(worker, {})
        kinds = {w: workers[w].kinds - k for w, k in given.items()}
        # a taker always has kinds of its own, so none should be empty
        return {w: k for w, k in kinds.items() if k}

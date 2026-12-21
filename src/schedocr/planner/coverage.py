"""Which kinds each worker runs as workers die and come back (03-design §3.10): kinds left
only on dead workers go to live ones, and are given back when their worker restarts.

Coverage decides; the planner owns the workers and applies the placements it returns.
"""

from __future__ import annotations

from collections.abc import Mapping

from schedocr.core.ids import WorkerId
from schedocr.core.kinds import TaskKind
from schedocr.planner.placement import Assignment
from schedocr.planner.state import WorkerState


class Coverage:
    def __init__(self, kinds: frozenset[TaskKind]) -> None:
        self._kinds = kinds
        # kinds a live worker took over from a dead one: owner -> taker -> kinds
        self._covering: dict[WorkerId, dict[WorkerId, frozenset[TaskKind]]] = {}

    def cover(self, workers: Mapping[WorkerId, WorkerState]) -> Assignment:
        """The live workers' kinds such that every kind runs on some live worker: a kind left
        only on dead workers goes to the live worker that runs the fewest kinds. Empty if
        nothing changes or no worker is alive."""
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
        """``worker`` runs its former kinds again: what the others took from it goes back.
        A taker always keeps kinds of its own (a kind goes to a live worker that has some),
        so none is left with nothing; the filter below only guards that."""
        given = self._covering.pop(worker, {})
        kinds = {w: workers[w].kinds - k for w, k in given.items()}
        return {w: k for w, k in kinds.items() if k}

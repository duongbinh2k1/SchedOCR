"""Which kinds each worker runs over a run (03-design §3.10): the placement policy's initial
assignment, kinds of a dead worker covered by live ones, given back when it restarts."""

from __future__ import annotations

from collections.abc import Mapping

from schedocr.core.events import Ev
from schedocr.core.ids import WorkerId
from schedocr.core.kinds import TaskKind
from schedocr.planner.state import Emit, WorkerState


class Coverage:
    def __init__(
        self, workers: Mapping[WorkerId, WorkerState], kinds: frozenset[TaskKind], emit: Emit
    ) -> None:
        self._workers = workers
        self._kinds = kinds
        self._emit = emit
        # kinds a live worker took over from a dead one, given back when it restarts
        self._covering: dict[WorkerId, dict[WorkerId, frozenset[TaskKind]]] = {}

    def place(self, kinds: Mapping[WorkerId, frozenset[TaskKind]], now_ns: int) -> None:
        """Set the kinds of these workers; a change is a ``placement`` event."""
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

    def cover(self, now_ns: int) -> None:
        """Every kind runs on some live worker: a kind left only on dead workers goes to the
        live worker that runs the fewest kinds."""
        live = [w for w in self._workers.values() if w.alive]
        if not live:
            return
        covered = frozenset().union(*(w.kinds for w in live))
        new = {w.worker_id: w.kinds for w in live}
        for kind in sorted(self._kinds - covered):
            taker = min(new, key=lambda w: (len(new[w]), w))
            new[taker] = new[taker] | {kind}
            owners = [w.worker_id for w in self._workers.values() if kind in w.kinds]
            for owner in owners:
                given = self._covering.setdefault(owner, {})
                given[taker] = given.get(taker, frozenset()) | {kind}
        self.place(new, now_ns)

    def restarted(self, worker_id: WorkerId, now_ns: int) -> None:
        """The worker runs its former kinds again: the live workers give back what they took."""
        given = self._covering.pop(worker_id, {})
        kinds = {w: self._workers[w].kinds - k for w, k in given.items()}
        self.place({w: k for w, k in kinds.items() if k}, now_ns)

"""What the planner learns while it runs (03-design §3.2): which kinds create which."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

from schedocr.core.kinds import TaskKind


@dataclass(slots=True)
class KindStats:
    edges_seen: set[tuple[TaskKind, TaskKind]] = field(default_factory=set)

    def record_children(self, parent: TaskKind, children: Iterable[TaskKind]) -> None:
        self.edges_seen.update((parent, c) for c in children)

    def edges(self) -> set[tuple[TaskKind, TaskKind]]:
        """(parent kind, child kind) pairs seen so far."""
        return set(self.edges_seen)

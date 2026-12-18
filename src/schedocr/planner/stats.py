"""What the planner learns while it runs (03-design §3.2): which kinds create which."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field

from schedocr.core.kinds import TaskKind


@dataclass(slots=True)
class KindStats:
    children: Counter[tuple[TaskKind, TaskKind]] = field(default_factory=Counter)

    def record_children(self, parent: TaskKind, children: Iterable[TaskKind]) -> None:
        self.children.update((parent, c) for c in children)

    def edges(self) -> set[tuple[TaskKind, TaskKind]]:
        """(parent kind, child kind) pairs seen so far."""
        return set(self.children)

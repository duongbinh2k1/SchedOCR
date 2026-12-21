"""What the planner learns while it runs (03-design §3.2): which kinds create which."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

from schedocr.core.kinds import TaskKind


@dataclass(slots=True)
class KindStats:
    # child kind -> the kinds seen to create it
    _parents: dict[TaskKind, set[TaskKind]] = field(default_factory=dict, init=False)

    def record_children(self, parent: TaskKind, children: Iterable[TaskKind]) -> None:
        for child in children:
            self._parents.setdefault(child, set()).add(parent)

    def parents_of(self, child: TaskKind) -> frozenset[TaskKind]:
        """The kinds seen so far to create ``child``."""
        return frozenset(self._parents.get(child, ()))

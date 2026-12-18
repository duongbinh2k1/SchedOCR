"""What the planner learns while it runs (03-design §3.2): GPU time per page and which kinds
create which."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field

from schedocr.core.kinds import TaskKind

EMA_WEIGHT = 0.2  # weight of the newest page in the moving average


@dataclass(slots=True)
class KindStats:
    children: Counter[tuple[TaskKind, TaskKind]] = field(default_factory=Counter)
    page_ns: float | None = None  # GPU time per finished page (moving average)

    def record_children(self, parent: TaskKind, children: Iterable[TaskKind]) -> None:
        self.children.update((parent, c) for c in children)

    def record_page(self, gpu_ns: float) -> None:
        old = self.page_ns
        self.page_ns = gpu_ns if old is None else (1 - EMA_WEIGHT) * old + EMA_WEIGHT * gpu_ns

    def edges(self) -> set[tuple[TaskKind, TaskKind]]:
        """(parent kind, child kind) pairs seen so far."""
        return set(self.children)

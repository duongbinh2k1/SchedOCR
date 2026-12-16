"""What the planner learns while it runs (03-design §3.2): batch and per-task times per kind,
and which kinds create which, how many per parent (fan-out)."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field

from schedocr.core.kinds import TaskKind

EMA_WEIGHT = 0.2  # weight of the newest batch in the moving averages


@dataclass(slots=True)
class KindStats:
    batch_ns: dict[TaskKind, float] = field(default_factory=dict)
    task_ns: dict[TaskKind, float] = field(default_factory=dict)
    parents_done: Counter[TaskKind] = field(default_factory=Counter)
    children: Counter[tuple[TaskKind, TaskKind]] = field(default_factory=Counter)
    page_ns: float | None = None  # GPU time per finished page (moving average)

    def record_batch(self, kind: TaskKind, n: int, wall_ns: int) -> None:
        _ema(self.batch_ns, kind, wall_ns)
        _ema(self.task_ns, kind, wall_ns / max(1, n))

    def record_children(self, parent: TaskKind, children: Iterable[TaskKind]) -> None:
        self.parents_done[parent] += 1
        self.children.update((parent, c) for c in children)

    def record_page(self, gpu_ns: float) -> None:
        old = self.page_ns
        self.page_ns = gpu_ns if old is None else (1 - EMA_WEIGHT) * old + EMA_WEIGHT * gpu_ns

    def measured(self, kind: TaskKind) -> bool:
        return kind in self.batch_ns

    def edges(self) -> set[tuple[TaskKind, TaskKind]]:
        """(parent kind, child kind) pairs seen so far."""
        return set(self.children)

    def fanout(self, parent: TaskKind, child: TaskKind) -> float:
        """Children of ``child`` kind per finished task of ``parent`` kind."""
        done = self.parents_done[parent]
        return self.children[(parent, child)] / done if done else 0.0


def _ema(table: dict[TaskKind, float], kind: TaskKind, value: float) -> None:
    old = table.get(kind)
    table[kind] = value if old is None else (1 - EMA_WEIGHT) * old + EMA_WEIGHT * value

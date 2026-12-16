"""What the planner knows: jobs and their page DAGs, ready queues, workers (03-design §3.2)."""

from __future__ import annotations

import heapq
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field

from schedocr.core.commands import Command
from schedocr.core.contracts import TaskOutput
from schedocr.core.ids import JobId, PageId, TaskId, WorkerId
from schedocr.core.jobs import Job, Page, Task
from schedocr.core.kinds import ModelKey, TaskKind

OrderKey = tuple[int, ...]


@dataclass(slots=True)
class PageState:
    page: Page
    outstanding: int = 0  # tasks queued or running
    tasks: dict[TaskId, Task] = field(default_factory=dict)
    outputs: dict[TaskId, TaskOutput] = field(default_factory=dict)


@dataclass(slots=True)
class JobState:
    job: Job
    pages_left: set[PageId]
    failed: str | None = None  # the reason, once failed


@dataclass(slots=True)
class WorkerState:
    worker_id: WorkerId
    budget_bytes: int
    kinds: frozenset[TaskKind]  # the kinds it may run (placement)
    resident: dict[ModelKey, int] = field(default_factory=dict)  # model → weights bytes
    last_used_ns: dict[ModelKey, int] = field(default_factory=dict)
    running: Command | None = None
    alive: bool = True

    @property
    def idle(self) -> bool:
        return self.alive and self.running is None

    def free_bytes(self, context_bytes: int) -> int:
        """Budget left once the context and the resident weights are paid for."""
        return self.budget_bytes - context_bytes - sum(self.resident.values())


class ReadyQueues:
    """Ready tasks per kind, each queue kept in the ordering policy's order."""

    def __init__(self, key: Callable[[Task], OrderKey]) -> None:
        self._key = key
        self._heaps: dict[TaskKind, list[tuple[OrderKey, TaskId, Task]]] = {}

    def push(self, task: Task) -> None:
        heap = self._heaps.setdefault(task.kind, [])
        heapq.heappush(heap, (self._key(task), task.task_id, task))

    def head(self, kind: TaskKind) -> Task | None:
        heap = self._heaps.get(kind)
        return heap[0][2] if heap else None

    def head_key(self, kind: TaskKind) -> OrderKey | None:
        heap = self._heaps.get(kind)
        return heap[0][0] if heap else None

    def pop(self, kind: TaskKind, n: int) -> list[Task]:
        heap = self._heaps.get(kind, [])
        return [heapq.heappop(heap)[2] for _ in range(min(n, len(heap)))]

    def remove_job(self, job_id: JobId) -> list[Task]:
        """Drop every queued task of a job (it failed); returns them."""
        removed: list[Task] = []
        for kind, heap in self._heaps.items():
            keep = [e for e in heap if e[2].job_id != job_id]
            removed += [e[2] for e in heap if e[2].job_id == job_id]
            heapq.heapify(keep)
            self._heaps[kind] = keep
        return removed

    def kinds(self) -> Iterator[TaskKind]:
        return (k for k, heap in self._heaps.items() if heap)

    def __len__(self) -> int:
        return sum(len(h) for h in self._heaps.values())

    def count(self, kind: TaskKind) -> int:
        return len(self._heaps.get(kind, ()))

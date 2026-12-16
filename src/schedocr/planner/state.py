"""What the planner knows: jobs and their page DAGs, ready queues, workers (03-design §3.2)."""

from __future__ import annotations

import bisect
from collections.abc import Callable, Iterable, Iterator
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
    gpu_ns: float = 0.0  # its tasks' shares of their batches' time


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
    """Ready tasks per kind, each queue kept sorted in the ordering policy's order. Batching
    looks at a window at the front of a queue and takes the tasks it picks."""

    def __init__(self, key: Callable[[Task], OrderKey]) -> None:
        self._key = key
        self._queues: dict[TaskKind, list[tuple[OrderKey, TaskId, Task]]] = {}

    def push(self, task: Task) -> None:
        bisect.insort(self._queues.setdefault(task.kind, []), (self._key(task), task.task_id, task))

    def head(self, kind: TaskKind) -> Task | None:
        queue = self._queues.get(kind)
        return queue[0][2] if queue else None

    def head_key(self, kind: TaskKind) -> OrderKey | None:
        queue = self._queues.get(kind)
        return queue[0][0] if queue else None

    def peek(self, kind: TaskKind, n: int) -> list[Task]:
        """The first ``n`` tasks of a kind, in order."""
        return [e[2] for e in self._queues.get(kind, [])[:n]]

    def take(self, kind: TaskKind, tasks: Iterable[Task]) -> None:
        ids = {t.task_id for t in tasks}
        queue = self._queues.get(kind, [])
        kept = [e for e in queue if e[1] not in ids]
        if len(queue) - len(kept) != len(ids):
            raise ValueError("taking tasks that are not queued")
        self._queues[kind] = kept

    def pop(self, kind: TaskKind, n: int) -> list[Task]:
        tasks = self.peek(kind, n)
        self.take(kind, tasks)
        return tasks

    def remove_job(self, job_id: JobId) -> list[Task]:
        """Drop every queued task of a job (it failed); returns them."""
        removed: list[Task] = []
        for kind, queue in self._queues.items():
            removed += [e[2] for e in queue if e[2].job_id == job_id]
            self._queues[kind] = [e for e in queue if e[2].job_id != job_id]
        return removed

    def kinds(self) -> Iterator[TaskKind]:
        return (k for k, queue in self._queues.items() if queue)

    def __len__(self) -> int:
        return sum(len(q) for q in self._queues.values())

    def count(self, kind: TaskKind) -> int:
        return len(self._queues.get(kind, ()))

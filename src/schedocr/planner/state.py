"""The planner's state types (03-design §3.2): job, page and worker records, and the
ready queues."""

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
Emit = Callable[..., None]  # emit(ev, now_ns, **fields): an event for the log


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


@dataclass(slots=True)
class WorkerState:
    worker_id: WorkerId
    budget_bytes: int
    overhead_bytes: int  # held outside the runtime's allocator (CUDA context, growth)
    kinds: frozenset[TaskKind]  # the kinds it may run (placement)
    resident: dict[ModelKey, int] = field(default_factory=dict)  # model → weights bytes
    last_used_ns: dict[ModelKey, int] = field(default_factory=dict)
    # the free memory at which loading a model ran out of memory: it is loaded here again
    # only with more room. An OOM with the most room the worker can get may be transient and
    # is retried once (§3.7). Both forgotten when the model loads or the worker restarts.
    load_floor: dict[ModelKey, int] = field(default_factory=dict)
    load_tried_at: dict[ModelKey, int] = field(default_factory=dict)  # its one more try
    running: Command | None = None
    alive: bool = True

    @property
    def idle(self) -> bool:
        return self.alive and self.running is None

    def free_bytes(self) -> int:
        """Budget left once the overhead and the resident weights are paid for."""
        return self.budget_bytes - self.overhead_bytes - sum(self.resident.values())

    def room_with_only(self, weights_bytes: int) -> int:
        """The most it can ever free for a batch of a model of ``weights_bytes``."""
        return self.budget_bytes - self.overhead_bytes - weights_bytes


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

    def remove_job(self, job_id: JobId) -> None:
        """Drop every queued task of a job (it failed)."""
        for kind, queue in self._queues.items():
            self._queues[kind] = [e for e in queue if e[2].job_id != job_id]

    def kinds(self) -> Iterator[TaskKind]:
        return (k for k, queue in self._queues.items() if queue)

    def count(self, kind: TaskKind) -> int:
        return len(self._queues.get(kind, ()))

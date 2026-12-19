"""Commands the planner sends to workers and the results workers send back."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TypeAlias

from schedocr.core.contracts import TaskOutput
from schedocr.core.ids import TaskId, WorkerId
from schedocr.core.jobs import Task
from schedocr.core.kinds import ModelKey


@dataclass(frozen=True, slots=True)
class Load:
    worker: WorkerId
    model: ModelKey


@dataclass(frozen=True, slots=True)
class Evict:
    worker: WorkerId
    model: ModelKey


@dataclass(frozen=True, slots=True)
class Run:
    worker: WorkerId
    model: ModelKey
    tasks: tuple[Task, ...]


Command: TypeAlias = Load | Evict | Run


@dataclass(frozen=True, slots=True)
class Timing:
    wall_ns: int  # whole command, as the worker saw it
    compute_ns: int  # inside the model call
    input_ns: int  # preparing inputs (crops, transfer)


@dataclass(frozen=True, slots=True)
class Loaded:
    worker: WorkerId
    model: ModelKey
    weights_bytes: int  # device reading growth over the load (device-wide on WSL2)
    timing: Timing


@dataclass(frozen=True, slots=True)
class Evicted:
    worker: WorkerId
    model: ModelKey
    timing: Timing


@dataclass(frozen=True, slots=True)
class RunDone:
    worker: WorkerId
    model: ModelKey
    outputs: dict[TaskId, TaskOutput]
    timing: Timing
    # device memory above the worker's baseline, read once after the run (device-wide on
    # WSL2: with several workers it includes theirs)
    peak_bytes: int
    reserved_peak_bytes: int = 0  # the allocator's high-water mark during the run


@dataclass(frozen=True, slots=True)
class RunOom:
    """The batch did not fit the worker's budget; the model is still loaded and usable. The
    planner knows what memory it expected to be free, from its own accounting."""

    worker: WorkerId
    model: ModelKey
    tasks: tuple[Task, ...]


@dataclass(frozen=True, slots=True)
class LoadOom:
    """Loading ran out of memory (the weights, or the warm-up input run after them); the
    worker holds nothing of the model."""

    worker: WorkerId
    model: ModelKey


@dataclass(frozen=True, slots=True)
class WorkerDied:
    worker: WorkerId
    reason: str
    sent: bool = True  # False: found dead when its command was sent, so nothing of it ran


Result: TypeAlias = Loaded | LoadOom | Evicted | RunDone | RunOom | WorkerDied

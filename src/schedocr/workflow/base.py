"""The workflow interface: the page DAG, as pure task expansion, and page assembly.

The planner asks the workflow which tasks a page starts with and which tasks a finished
task's output creates; it never encodes the pipeline itself. The worker asks it for each
task's input image. Once every task of a page has finished, the node has the page assembled
into a document (Markdown and blocks) by the workflow's :class:`Assembler`, in a CPU
process. Assembly may ask for more tasks (e.g. recognizing a region no detected line
covers): it never runs a model itself, it returns :class:`NeedsTasks` and the planner
schedules them on the page, after which the page is assembled again.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Protocol

from schedocr.core.contracts import Box, Image, TaskOutput
from schedocr.core.ids import TaskId
from schedocr.core.jobs import Job, Page, Task
from schedocr.core.kinds import TaskKind
from schedocr.core.registry import Registry

NewTaskId = Callable[[], TaskId]


@dataclass(frozen=True, slots=True)
class PageOutputs:
    """Every task of a page and its output, once all have finished."""

    page: Page
    tasks: Mapping[TaskId, Task]
    outputs: Mapping[TaskId, TaskOutput]


@dataclass(frozen=True, slots=True)
class Block:
    """One block of an assembled page, in reading order."""

    label: str
    box: Box
    content: str
    image: str | None = None  # for a figure: its key in the page's ``images``


@dataclass(frozen=True, slots=True)
class PageDocument:
    markdown: str
    blocks: tuple[Block, ...]
    # the figures cut from the page (JPEG), by the path the Markdown links them at
    images: Mapping[str, bytes] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class TaskRequest:
    """A task assembly needs, before the planner gives it an id: a model input cut from the
    page at ``box``."""

    kind: TaskKind
    box: Box
    attrs: Mapping[str, object] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class NeedsTasks:
    requests: tuple[TaskRequest, ...]


class Assembler(Protocol):
    def assemble(
        self, page: PageOutputs, image: Image, *, final: bool = False
    ) -> PageDocument | NeedsTasks:
        """The page's document; or, unless ``final``, the tasks still needed for it."""


class Workflow(Protocol):
    name: str
    kinds: frozenset[TaskKind]  # every kind this workflow may create
    # kinds every page runs before anything else (the fixed placement keeps them off the
    # autoregressive worker)
    head_kinds: frozenset[TaskKind]

    def start(self, job: Job, page: Page, new_id: NewTaskId) -> list[Task]:
        """The root tasks of ``page``."""

    def children(self, task: Task, output: TaskOutput, new_id: NewTaskId) -> list[Task]:
        """Tasks created by ``task``'s output (e.g. regions → crops); may be empty."""

    def input_image(self, task: Task, page: Image) -> Image:
        """The model input of ``task``, cut from its page image (run in the worker)."""

    def assembler(self) -> Assembler:
        """A page assembler (built in the assembly process; may import heavy libraries)."""


workflows: Registry[Workflow] = Registry("workflow")

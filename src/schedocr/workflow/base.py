"""The workflow interface: the page DAG, as pure task expansion, and page assembly.

Once a page's tasks have finished, an :class:`Assembler` builds its document in a CPU process.
It never runs a model: it may return :class:`NeedsTasks`, and the page is assembled again once
the planner has run them.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from enum import StrEnum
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


class Role(StrEnum):
    """What a block is, whichever workflow found it."""

    TITLE = "title"  # of the document
    HEADING = "heading"
    TEXT = "text"
    LINES = "lines"  # text whose line breaks count: contents, references, algorithms
    TABLE = "table"  # its content is HTML
    FORMULA = "formula"  # its content is LaTeX
    FORMULA_NUMBER = "formula_number"
    FIGURE = "figure"
    CAPTION = "caption"
    MARGIN = "margin"  # headers, footers, page numbers, notes: left out of the Markdown


@dataclass(frozen=True, slots=True)
class Block:
    label: str  # the workflow's own name for its kind
    role: Role
    box: Box
    content: str
    image: str | None = None  # for a figure: its name in the page's ``images``


@dataclass(frozen=True, slots=True)
class PageDocument:
    markdown: str  # links figure ``name`` at ``figure_link(name)``
    blocks: tuple[Block, ...]  # in reading order
    images: Mapping[str, bytes] = field(default_factory=dict)  # figures as JPEG, by name


def figure_link(name: str, page: int | None = None) -> str:
    """Where Markdown links figure ``name``. A document of several pages adds the ``page`` index,
    as two pages may each have a figure of that name."""
    return f"imgs/{name}" if page is None else f"imgs/{page}/{name}"


@dataclass(frozen=True, slots=True)
class TaskRequest:
    """A task assembly needs: a model input cut from the page at ``box``."""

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
        """The page's document or, unless ``final``, the tasks still needed for it."""


class Workflow(Protocol):
    name: str
    kinds: frozenset[TaskKind]  # every kind this workflow may create
    # kinds every page runs first; the fixed placement keeps them off the autoregressive worker
    head_kinds: frozenset[TaskKind]

    def start(self, job: Job, page: Page, new_id: NewTaskId) -> list[Task]:
        """The root tasks of ``page``."""

    def children(self, task: Task, output: TaskOutput, new_id: NewTaskId) -> list[Task]:
        """Tasks created by ``task``'s output, such as crops of its regions; may be empty."""

    def input_image(self, task: Task, page: Image) -> Image:
        """The model input of ``task``, cut from its page image. Runs in the worker."""

    def assembler(self) -> Assembler:
        """Called in the assembly process; may import heavy libraries."""


workflows: Registry[Workflow] = Registry("workflow")

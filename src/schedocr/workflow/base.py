"""The workflow interface: the page DAG, as pure task expansion.

The planner asks the workflow which tasks a page starts with and which tasks a finished
task's output creates; it never encodes the pipeline itself. Assembling a finished page
into Markdown/JSON is a separate, CPU-side step (see each workflow's ``assemble`` module).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol

from schedocr.core.contracts import TaskOutput
from schedocr.core.ids import TaskId
from schedocr.core.jobs import Job, Page, Task
from schedocr.core.kinds import TaskKind
from schedocr.core.registry import Registry

NewTaskId = Callable[[], TaskId]


class Workflow(Protocol):
    name: str
    kinds: frozenset[TaskKind]  # every kind this workflow may create

    def start(self, job: Job, page: Page, new_id: NewTaskId) -> list[Task]:
        """The root tasks of ``page``."""

    def children(self, task: Task, output: TaskOutput, new_id: NewTaskId) -> list[Task]:
        """Tasks created by ``task``'s output (e.g. regions → crops); may be empty."""


workflows: Registry[Workflow] = Registry("workflow")

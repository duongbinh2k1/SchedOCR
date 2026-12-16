"""PP-StructureV3 as task expansion.

    page ─┬─► layout ──► table regions ──► table
          │          └─► formula regions ──► formula
          └─► text_det ──► text lines ──► text_rec

Layout and text detection both run on the whole page, independently. Assembly (reading
order, blocks, Markdown) is PaddleX's code, in ``assemble.py``, loaded only where pages are
assembled.
"""

from __future__ import annotations

from dataclasses import replace

from schedocr.core.contracts import (
    Box,
    Image,
    LayoutOutput,
    Polygon,
    TaskOutput,
    TextDetOutput,
)
from schedocr.core.jobs import Job, Page, Task
from schedocr.core.kinds import TaskKind
from schedocr.workflow.base import Assembler, NewTaskId, workflows

TABLE_LABELS = frozenset({"table"})
FORMULA_LABELS = frozenset({"formula"})


@workflows.register("ppstructure-v3")
class PPStructureV3:
    name = "ppstructure-v3"
    kinds = frozenset(TaskKind)

    def __init__(
        self,
        table_labels: frozenset[str] = TABLE_LABELS,
        formula_labels: frozenset[str] = FORMULA_LABELS,
    ) -> None:
        self._table_labels = table_labels
        self._formula_labels = formula_labels

    def start(self, job: Job, page: Page, new_id: NewTaskId) -> list[Task]:
        return [
            Task(
                new_id(),
                kind,
                page.page_id,
                job.job_id,
                job.deadline_ns,
                page.width,
                page.height,
            )
            for kind in (TaskKind.LAYOUT, TaskKind.TEXT_DET)
        ]

    def children(self, task: Task, output: TaskOutput, new_id: NewTaskId) -> list[Task]:
        if task.kind is TaskKind.LAYOUT:
            assert isinstance(output, LayoutOutput)
            out = []
            for region in output.regions:
                if region.label in self._table_labels:
                    kind = TaskKind.TABLE
                elif region.label in self._formula_labels:
                    kind = TaskKind.FORMULA
                else:
                    continue
                out.append(_crop(task, kind, region.box, new_id, {"label": region.label}))
            return out
        if task.kind is TaskKind.TEXT_DET:
            assert isinstance(output, TextDetOutput)
            return [
                _crop(
                    task,
                    TaskKind.TEXT_REC,
                    bounding_box(line.polygon),
                    new_id,
                    {"polygon": line.polygon},
                )
                for line in output.lines
            ]
        return []

    def input_image(self, task: Task, page: Image) -> Image:
        # imported here: OpenCV is for the worker; the planner only expands tasks
        from schedocr.workflow.ppstructure.inputs import crop_box, crop_quad

        if task.box is None:
            return page
        polygon = task.attrs.get("polygon")
        if task.kind is TaskKind.TEXT_REC and isinstance(polygon, tuple) and len(polygon) == 4:
            return crop_quad(page, polygon)
        return crop_box(page, task.box)

    def assembler(self) -> Assembler:
        # imported here: PaddleX's assembly code takes seconds to import, and only the
        # assembly processes need it
        from schedocr.workflow.ppstructure.assemble import PaddleXAssembler

        return PaddleXAssembler()


def bounding_box(polygon: Polygon) -> Box:
    xs = [x for x, _ in polygon]
    ys = [y for _, y in polygon]
    return min(xs), min(ys), max(xs), max(ys)


def _crop(
    parent: Task, kind: TaskKind, box: Box, new_id: NewTaskId, attrs: dict[str, object]
) -> Task:
    x0, y0, x1, y1 = box
    return replace(
        parent,
        task_id=new_id(),
        kind=kind,
        width=max(1, x1 - x0),
        height=max(1, y1 - y0),
        box=box,
        parent=parent.task_id,
        attrs=attrs,
    )

"""PP-StructureV3 as task expansion.

    page ──► layout ─┬─► formula regions ──► formula
                     ├─► table regions ──► table          (formulas painted white)
                     └─► text_det ──► text lines ──► text_rec   (formulas painted white)

As in the reference pipeline, text detection runs after layout on the page with formula
regions painted white, and every crop but the formulas' is cut from that page: the
formula boxes travel with the tasks (``MASK_ATTR``) and are painted in the worker. Assembly
(reading order, blocks, Markdown) is PaddleX's code, in ``assemble.py``, loaded only where
pages are assembled.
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
# Task attribute: page boxes painted white in the task's input (the page's formula regions).
MASK_ATTR = "mask"


@workflows.register("ppstructure-v3")
class PPStructureV3:
    name = "ppstructure-v3"
    kinds = frozenset(TaskKind)
    head_kinds = frozenset({TaskKind.LAYOUT, TaskKind.TEXT_DET})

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
                TaskKind.LAYOUT,
                page.page_id,
                job.job_id,
                job.deadline_ns,
                page.width,
                page.height,
            )
        ]

    def children(self, task: Task, output: TaskOutput, new_id: NewTaskId) -> list[Task]:
        if task.kind is TaskKind.LAYOUT:
            assert isinstance(output, LayoutOutput)
            formulas = tuple(r.box for r in output.regions if r.label in self._formula_labels)
            mask: dict[str, object] = {MASK_ATTR: formulas} if formulas else {}
            out = [replace(task, task_id=new_id(), kind=TaskKind.TEXT_DET, parent=task.task_id,
                           attrs=mask)]  # fmt: skip
            for region in output.regions:
                if region.label in self._table_labels:
                    attrs = {"label": region.label, **mask}
                    out.append(_crop(task, TaskKind.TABLE, region.box, new_id, attrs))
                elif region.label in self._formula_labels:
                    attrs = {"label": region.label}
                    crop = _crop(task, TaskKind.FORMULA, region.box, new_id, attrs)
                    out.append(replace(crop, hints=region.hints))
            return out
        if task.kind is TaskKind.TEXT_DET:
            assert isinstance(output, TextDetOutput)
            mask = {MASK_ATTR: task.attrs[MASK_ATTR]} if MASK_ATTR in task.attrs else {}
            return [
                _crop(
                    task,
                    TaskKind.TEXT_REC,
                    bounding_box(line.polygon),
                    new_id,
                    {"polygon": line.polygon, **mask},
                )
                for line in output.lines
            ]
        return []

    def input_image(self, task: Task, page: Image) -> Image:
        # imported here: OpenCV is for the worker; the planner only expands tasks
        from schedocr.workflow.ppstructure.inputs import crop_box, crop_quad, paint_white

        mask = mask_of(task)
        if task.box is None:
            return paint_white(page, mask)
        polygon = task.attrs.get("polygon")
        if task.kind is TaskKind.TEXT_REC and isinstance(polygon, tuple) and len(polygon) == 4:
            return crop_quad(page, polygon, mask)
        return crop_box(page, task.box, mask)

    def annotate(self, task: Task, output: TaskOutput, page: Image) -> TaskOutput:
        """Ink hints on formula regions: a formula's output length (and so its batch time)
        follows its number of symbols."""
        if not isinstance(output, LayoutOutput):
            return output
        from schedocr.workflow.ppstructure.inputs import ink_hints

        regions = tuple(
            replace(r, hints=ink_hints(page, r.box)) if r.label in self._formula_labels else r
            for r in output.regions
        )
        return replace(output, regions=regions)

    def assembler(self) -> Assembler:
        # imported here: PaddleX's assembly code takes seconds to import, and only the
        # assembly processes need it
        from schedocr.workflow.ppstructure.assemble import PaddleXAssembler

        return PaddleXAssembler()


def mask_of(task: Task) -> tuple[Box, ...]:
    mask = task.attrs.get(MASK_ATTR, ())
    assert isinstance(mask, tuple)
    return mask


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

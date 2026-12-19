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

import math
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
# PaddleOCR rotates a line crop this much taller than wide by 90° (vertical text).
VERTICAL_RATIO = 1.5


@workflows.register("ppstructure-v3")
class PPStructureV3:
    name = "ppstructure-v3"
    kinds = frozenset(
        {TaskKind.LAYOUT, TaskKind.TEXT_DET, TaskKind.TEXT_REC, TaskKind.TABLE, TaskKind.FORMULA}
    )
    head_kinds = frozenset({TaskKind.LAYOUT, TaskKind.TEXT_DET})

    def start(self, job: Job, page: Page, new_id: NewTaskId) -> list[Task]:
        return [
            Task(
                new_id(),
                TaskKind.LAYOUT,
                page.page_id,
                job.job_id,
                page.width,
                page.height,
            )
        ]

    def children(self, task: Task, output: TaskOutput, new_id: NewTaskId) -> list[Task]:
        # layout and text_det run on the whole page: their task size is the page's. A region
        # or line with nothing inside the page has no input, and gets no task.
        page_box = (0, 0, task.width, task.height)
        if task.kind is TaskKind.LAYOUT:
            assert isinstance(output, LayoutOutput)
            formulas = tuple(r.box for r in output.regions if r.label in FORMULA_LABELS)
            mask: dict[str, object] = {MASK_ATTR: formulas} if formulas else {}
            out = [replace(task, task_id=new_id(), kind=TaskKind.TEXT_DET, parent=task.task_id,
                           attrs=mask)]  # fmt: skip
            for region in output.regions:
                box = clip(region.box, page_box)
                if box is None:
                    continue
                if region.label in TABLE_LABELS:
                    attrs = {"label": region.label, **mask}
                    out.append(_crop(task, TaskKind.TABLE, box, new_id, attrs))
                elif region.label in FORMULA_LABELS:
                    attrs = {"label": region.label}
                    out.append(_crop(task, TaskKind.FORMULA, box, new_id, attrs))
            return out
        if task.kind is TaskKind.TEXT_DET:
            assert isinstance(output, TextDetOutput)
            mask = {MASK_ATTR: task.attrs[MASK_ATTR]} if MASK_ATTR in task.attrs else {}
            out = []
            for line in output.lines:
                box = clip(bounding_box(line.polygon), page_box)
                quad = len(line.polygon) == 4
                if box is None or (quad and degenerate(line.polygon)):
                    continue
                attrs = {"polygon": line.polygon, **mask}
                # a 4-point line is cut by its perspective crop: the input's size is that
                # crop's (rotated if vertical), not its bounding box's
                size = line_input_size(line.polygon) if quad else None
                out.append(_crop(task, TaskKind.TEXT_REC, box, new_id, attrs, size))
            return out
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


def clip(box: Box, page: Box) -> Box | None:
    """``box`` cut to ``page``; None if nothing of it is inside."""
    x0, y0 = max(box[0], page[0]), max(box[1], page[1])
    x1, y1 = min(box[2], page[2]), min(box[3], page[3])
    return (x0, y0, x1, y1) if x1 > x0 and y1 > y0 else None


def quad_size(quad: Polygon) -> tuple[int, int]:
    """Width and height of the perspective crop of ``quad`` (``inputs.crop_quad``): its longer
    opposite edges."""
    (ax, ay), (bx, by), (cx, cy), (dx, dy) = quad
    width = int(max(math.hypot(ax - bx, ay - by), math.hypot(cx - dx, cy - dy)))
    height = int(max(math.hypot(ax - dx, ay - dy), math.hypot(bx - cx, by - cy)))
    return width, height


def degenerate(quad: Polygon) -> bool:
    """The perspective crop of ``quad`` would be under a pixel wide or high."""
    return min(quad_size(quad)) < 1


def line_input_size(quad: Polygon) -> tuple[int, int]:
    """Width and height of the text recognizer's input for the line: its perspective crop,
    turned by 90° when vertical (``VERTICAL_RATIO``)."""
    width, height = quad_size(quad)
    return (height, width) if height >= VERTICAL_RATIO * width else (width, height)


def _crop(
    parent: Task,
    kind: TaskKind,
    box: Box,
    new_id: NewTaskId,
    attrs: dict[str, object],
    size: tuple[int, int] | None = None,
) -> Task:
    """A task on ``box`` of the parent's page; ``size``: its input's, if not the box's."""
    x0, y0, x1, y1 = box
    width, height = size or (x1 - x0, y1 - y0)
    return replace(
        parent,
        task_id=new_id(),
        kind=kind,
        width=max(1, width),
        height=max(1, height),
        box=box,
        parent=parent.task_id,
        attrs=attrs,
    )

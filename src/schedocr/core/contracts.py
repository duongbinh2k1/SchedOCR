"""Task contracts: the typed input and output of each task kind, independent of any model.

An adapter for kind K takes :class:`TaskInput` items and returns K's output type. Outputs
carry ``output_tokens``: the decoding steps an autoregressive model spent on the output
(0 for other models), from which the planner learns run time and output-length prediction.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TypeAlias

import numpy as np
import numpy.typing as npt

from schedocr.core.jobs import Task
from schedocr.core.kinds import TaskKind

Image: TypeAlias = npt.NDArray[np.uint8]  # H x W x 3, BGR (as OpenCV decodes it)
Box: TypeAlias = tuple[int, int, int, int]  # x0, y0, x1, y1 in page pixels
Polygon: TypeAlias = tuple[tuple[int, int], ...]  # points in page pixels


@dataclass(frozen=True, slots=True)
class TaskInput:
    task: Task
    image: Image  # the page for layout and text_det, the crop for the other kinds


@dataclass(frozen=True, slots=True)
class Region:
    box: Box
    label: str  # layout class, e.g. "text", "table", "formula", "title"
    score: float
    order: int | None = None  # reading order, if the model gives one
    # facts about the region for the planner, added by the workflow in the worker (e.g.
    # ink components of a formula: its output length depends on them)
    hints: tuple[tuple[str, float], ...] = ()


@dataclass(frozen=True, slots=True)
class LayoutOutput:
    regions: tuple[Region, ...]
    output_tokens: int = 0


@dataclass(frozen=True, slots=True)
class TextLine:
    polygon: Polygon
    score: float


@dataclass(frozen=True, slots=True)
class TextDetOutput:
    lines: tuple[TextLine, ...]
    output_tokens: int = 0


@dataclass(frozen=True, slots=True)
class TextRecOutput:
    text: str
    score: float
    output_tokens: int = 0


@dataclass(frozen=True, slots=True)
class TableOutput:
    structure: tuple[str, ...]  # HTML tokens with empty cells, e.g. ("<tr>", "<td></td>", ...)
    cells: tuple[Polygon, ...]  # cells[i]: the i-th cell, in crop pixels
    output_tokens: int = 0


@dataclass(frozen=True, slots=True)
class FormulaOutput:
    latex: str
    output_tokens: int = 0


TaskOutput: TypeAlias = LayoutOutput | TextDetOutput | TextRecOutput | TableOutput | FormulaOutput

OUTPUT_TYPES: dict[TaskKind, type[TaskOutput]] = {
    TaskKind.LAYOUT: LayoutOutput,
    TaskKind.TEXT_DET: TextDetOutput,
    TaskKind.TEXT_REC: TextRecOutput,
    TaskKind.TABLE: TableOutput,
    TaskKind.FORMULA: FormulaOutput,
}


def check_output(kind: TaskKind, output: object) -> TaskOutput:
    """``output`` if it is ``kind``'s output type, else TypeError (used by the contract suite)."""
    expected = OUTPUT_TYPES[kind]
    if not isinstance(output, expected):
        raise TypeError(f"{kind} output must be {expected.__name__}, got {type(output).__name__}")
    return output

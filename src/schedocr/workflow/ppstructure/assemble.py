"""PP-StructureV3 page assembly, with PaddleX's own layout-parsing code (PaddleX 3.7.2).

Reading order (``xycut_enhanced``), grouping lines into blocks, title levels, filling table
cells with OCR text and Markdown formatting are PaddleX's, so a page assembled here matches
the reference pipeline given the same model outputs. This module only translates: the
page's task outputs become the dicts PaddleX expects, and its result becomes a
:class:`~schedocr.workflow.base.PageDocument`. Only pure-Python parts of PaddleX are
imported (no Paddle); importing them takes seconds, so this module is loaded only in the
assembly processes.

PaddleX's assembly calls a text recognizer on crops of the page (a line straddling two
blocks is read again per block; a block with no detected line is read whole). Here the
recognizer answers from the page's ``assembly`` recognition tasks and notes every crop it
cannot answer; the page then comes back as :class:`NeedsTasks` and is assembled again once
the planner has run them.

As in ``PPStructureV3.predict``, embedded images are gathered from the original page and
everything else (including extra recognitions) sees the page with formula regions painted
white.
"""

from __future__ import annotations

import copy
import io
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import numpy as np
from paddlex.inference.pipelines.components import convert_points_to_boxes
from paddlex.inference.pipelines.layout_parsing.pipeline_v2 import _LayoutParsingPipelineV2
from paddlex.inference.pipelines.layout_parsing.result_v2 import LayoutParsingResultV2
from paddlex.inference.pipelines.layout_parsing.utils import gather_imgs
from paddlex.inference.pipelines.ocr.result import OCRResult
from paddlex.inference.pipelines.table_recognition.table_recognition_post_processing import (
    get_table_recognition_res,
)

from schedocr.core.contracts import (
    Box,
    FormulaOutput,
    Image,
    LayoutOutput,
    Polygon,
    Region,
    TableOutput,
    TextRecOutput,
)
from schedocr.core.jobs import Task
from schedocr.core.kinds import TaskKind
from schedocr.workflow.base import (
    Block,
    NeedsTasks,
    PageDocument,
    PageOutputs,
    Role,
    TaskRequest,
    figure_link,
)
from schedocr.workflow.ppstructure.inputs import paint_white
from schedocr.workflow.ppstructure.workflow import MASK_ATTR, TABLE_LABELS, clip

# A recognition task assembly asked for carries this attribute.
ASSEMBLY_ATTR = "assembly"
# paddlex/configs/pipelines/PP-StructureV3.yaml (3.7.2).
MARKDOWN_IGNORE_LABELS = (
    "number",
    "footnote",
    "header",
    "header_image",
    "footer",
    "footer_image",
    "aside_text",
)
# The layout model's labels that are not plain text.
ROLES = {
    "doc_title": Role.TITLE,
    "paragraph_title": Role.HEADING,
    **dict.fromkeys(("content", "reference", "abstract", "algorithm"), Role.LINES),
    "table": Role.TABLE,
    "formula": Role.FORMULA,
    "formula_number": Role.FORMULA_NUMBER,
    **dict.fromkeys(("image", "chart", "seal"), Role.FIGURE),
    **dict.fromkeys(
        ("figure_title", "table_title", "chart_title", "vision_footnote"), Role.CAPTION
    ),
    **dict.fromkeys(MARKDOWN_IGNORE_LABELS, Role.MARGIN),
}
TEXT_REC_SCORE_THRESH = 0.0
JPEG_QUALITY = 90  # of the figures cut from a page
# ``SortQuadBoxes``: lines whose top-left corners are this close in y form one row.
SAME_ROW_PX = 10
# What an unanswered recognition returns: below any threshold, so PaddleX discards it.
_UNANSWERED: dict[str, Any] = {"rec_text": "", "rec_score": -1.0}

_MODEL_SETTINGS: dict[str, Any] = {
    "use_doc_preprocessor": False,
    "use_seal_recognition": False,
    "use_table_recognition": True,
    "use_formula_recognition": True,
    "use_chart_recognition": False,
    "use_region_detection": False,
    "format_block_content": False,
    "markdown_ignore_labels": list(MARKDOWN_IGNORE_LABELS),
}


@dataclass(frozen=True, slots=True)
class _Line:
    polygon: Polygon
    text: str
    score: float


@dataclass(frozen=True, slots=True)
class _Parts:
    """A page's outputs, sorted by what assembly does with them."""

    regions: tuple[Region, ...]
    lines: tuple[_Line, ...]
    tables: tuple[tuple[Box, TableOutput], ...]
    formulas: tuple[tuple[Box, FormulaOutput], ...]
    recognized: Mapping[Box, TextRecOutput]


class PaddleXAssembler:
    def assemble(
        self, page: PageOutputs, image: Image, *, final: bool = False
    ) -> PageDocument | NeedsTasks:
        if image.shape[:2] != (page.page.height, page.page.width):
            raise ValueError(f"image {image.shape[:2]} is not page {page.page.page_id}")
        parts = _parts(page)
        page_box = (0, 0, page.page.width, page.page.height)
        layout = {
            "boxes": [
                {"label": r.label, "score": r.score, "coordinate": list(map(float, r.box))}
                for r in parts.regions
                # PaddleX gives the n-th table region the n-th table result: a table region
                # that got no task (nothing of it inside the page) must not take a place
                if r.label not in TABLE_LABELS or clip(r.box, page_box) is not None
            ]
        }
        formulas = [
            {"rec_formula": f.latex, "dt_polys": list(map(float, box))} for box, f in parts.formulas
        ]
        imgs_in_doc = gather_imgs(image, layout["boxes"])
        mask = tuple(box for box, _ in parts.formulas)
        image = paint_white(image, mask)
        recognizer = _Recognizer(parts.recognized, image.shape[:2])
        ocr = _ocr_result(parts.lines, image)
        tables = _tables(parts.tables, ocr, formulas, imgs_in_doc)

        pipeline = object.__new__(_LayoutParsingPipelineV2)
        pipeline.general_ocr_pipeline = SimpleNamespace(
            text_rec_model=recognizer, text_rec_score_thresh=TEXT_REC_SCORE_THRESH
        )
        pipeline.use_doc_preprocessor = False
        pipeline.use_seal_recognition = False
        pipeline.use_table_recognition = True
        parsing = _LayoutParsingPipelineV2.get_layout_parsing_res(
            pipeline,
            image,
            region_det_res={"boxes": []},
            layout_det_res=layout,
            overall_ocr_res=ocr,
            table_res_list=tables,
            seal_res_list=[],
            chart_res_list=[],
            formula_res_list=formulas,
            text_rec_score_thresh=None,
            markdown_ignore_labels=list(MARKDOWN_IGNORE_LABELS),
        )
        if recognizer.missing and not final:
            return NeedsTasks(
                tuple(
                    TaskRequest(TaskKind.TEXT_REC, box, {ASSEMBLY_ATTR: True, MASK_ATTR: mask})
                    for box in recognizer.missing
                )
            )
        result = LayoutParsingResultV2(
            {
                "input_path": None,
                "page_index": None,
                "page_count": None,
                "width": page.page.width,
                "height": page.page.height,
                "doc_preprocessor_res": {"output_img": image},
                "layout_det_res": layout,
                "region_det_res": {"boxes": []},
                "overall_ocr_res": ocr,
                "table_res_list": tables,
                "seal_res_list": [],
                "chart_res_list": [],
                "formula_res_list": formulas,
                "parsing_res_list": parsing,
                "imgs_in_doc": imgs_in_doc,
                "model_settings": _MODEL_SETTINGS,
            }
        )
        markdown = result.markdown
        text = str(markdown["markdown_texts"])
        # PaddleX also hands over the crops of tables and formulas, which nothing links to
        images = {
            _name(path): _jpeg(img)
            for path, img in markdown["markdown_images"].items()
            if path in text
        }
        return PageDocument(text, tuple(_block(b, images) for b in parsing), images)


def _jpeg(image: Any) -> bytes:
    """A PIL image, encoded."""
    out = io.BytesIO()
    image.save(out, format="JPEG", quality=JPEG_QUALITY)
    return out.getvalue()


def _name(path: str) -> str:
    """The name of a figure PaddleX links at ``path``."""
    name = path.rpartition("/")[2]
    if path != figure_link(name):
        raise ValueError(f"PaddleX links a figure at {path}, not at {figure_link(name)}")
    return name


def _block(block: Any, images: Mapping[str, bytes]) -> Block:
    image = None if block.image is None else _name(str(block.image["path"]))
    return Block(
        block.label,
        ROLES.get(block.label, Role.TEXT),
        _int_box(block.bbox),
        block.content,
        image if image in images else None,
    )


def _parts(page: PageOutputs) -> _Parts:
    regions: list[Region] = []
    lines: list[_Line] = []
    tables: list[tuple[Box, TableOutput]] = []
    formulas: list[tuple[Box, FormulaOutput]] = []
    recognized: dict[Box, TextRecOutput] = {}
    for task_id, task in sorted(page.tasks.items()):
        output = page.outputs[task_id]
        match output:
            case LayoutOutput():
                regions += output.regions
            case TableOutput():
                tables.append((_box(task), output))
            case FormulaOutput():
                formulas.append((_box(task), output))
            case TextRecOutput() if task.attrs.get(ASSEMBLY_ATTR):
                recognized[_box(task)] = output
            case TextRecOutput():
                polygon = task.attrs["polygon"]
                assert isinstance(polygon, tuple)
                lines.append(_Line(polygon, output.text, output.score))
    return _Parts(tuple(regions), tuple(lines), tuple(tables), tuple(formulas), recognized)


def _int_box(values: Sequence[float]) -> Box:
    x0, y0, x1, y1 = (round(float(v)) for v in values)
    return x0, y0, x1, y1


def _box(task: Task) -> Box:
    if task.box is None:
        raise ValueError(f"{task.task_id}: a crop task without a box")
    return task.box


class _Recognizer:
    """Stands in for PaddleX's text recognition model during assembly."""

    def __init__(self, recognized: Mapping[Box, TextRecOutput], page_hw: tuple[int, ...]):
        self._recognized = recognized
        self._page_hw = tuple(page_hw)
        self.missing: dict[Box, None] = {}  # insertion-ordered set

    def __call__(self, inputs: Sequence[np.ndarray], **_: Any) -> list[dict[str, Any]]:
        return [self._one(crop) for crop in inputs]

    def _one(self, crop: np.ndarray) -> dict[str, Any]:
        if crop.size == 0:
            return _UNANSWERED
        box = self._box_of(crop)
        answer = self._recognized.get(box)
        if answer is None:
            self.missing.setdefault(box)
            return _UNANSWERED
        return {"rec_text": answer.text, "rec_score": answer.score}

    def _box_of(self, crop: np.ndarray) -> Box:
        """The page box a crop was sliced from: PaddleX slices views of (a copy of) the page."""
        root = crop
        while isinstance(root.base, np.ndarray):
            root = root.base
        if tuple(root.shape[:2]) != self._page_hw or root is crop:
            raise ValueError("assembly recognized an image that is not a slice of the page")
        offset = crop.__array_interface__["data"][0] - root.__array_interface__["data"][0]
        row, col = root.strides[0], root.strides[1]
        y0, x0 = offset // row, (offset % row) // col
        h, w = crop.shape[:2]
        return int(x0), int(y0), int(x0 + w), int(y0 + h)


def _row_sorted(lines: Sequence[_Line]) -> list[_Line]:
    """Lines in PaddleX ``SortQuadBoxes`` order: by top-left corner, rows left to right."""
    order = sorted(lines, key=lambda ln: (ln.polygon[0][1], ln.polygon[0][0]))
    for i in range(len(order) - 1):
        for j in range(i, -1, -1):
            (ax, ay), (bx, by) = order[j].polygon[0], order[j + 1].polygon[0]
            if abs(by - ay) < SAME_ROW_PX and bx < ax:
                order[j], order[j + 1] = order[j + 1], order[j]
            else:
                break
    return order


def _ocr_result(lines: Sequence[_Line], image: Image) -> OCRResult:
    """The page's OCR as PaddleX's OCR pipeline returns it (``text_type: general``)."""
    kept = [ln for ln in _row_sorted(lines) if ln.score >= TEXT_REC_SCORE_THRESH]
    polys = [np.asarray(ln.polygon, dtype=np.int32) for ln in kept]
    return OCRResult(
        {
            "input_path": None,
            "page_index": None,
            "doc_preprocessor_res": {"output_img": image},
            "dt_polys": list(polys),
            "text_type": "general",
            "text_rec_score_thresh": TEXT_REC_SCORE_THRESH,
            "return_word_box": False,
            "rec_texts": [ln.text for ln in kept],
            "rec_scores": [ln.score for ln in kept],
            "rec_polys": list(polys),
            "rec_labels": ["text"] * len(kept),
            "rec_boxes": convert_points_to_boxes(polys),
            "textline_orientation_angles": [-1] * len(kept),
            "vis_fonts": [],
        }
    )


def _box_entry(
    ocr: OCRResult, poly_box: Sequence[int], box: Sequence[float], text: str, score: float
) -> None:
    x0, y0, x1, y1 = poly_box
    poly = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    ocr["dt_polys"].append(poly)
    ocr["rec_texts"].append(text)
    boxes = ocr["rec_boxes"]
    ocr["rec_boxes"] = np.array([box]) if boxes.size == 0 else np.vstack((boxes, box))
    ocr["rec_polys"].append(poly)
    ocr["rec_scores"].append(score)


def _tables(
    tables: Sequence[tuple[Box, TableOutput]],
    ocr: OCRResult,
    formulas: Sequence[dict[str, Any]],
    imgs_in_doc: Sequence[dict[str, Any]],
) -> list[Any]:
    """Cells filled with the page's OCR, formulas (as ``$...$``) and image placeholders,
    as PP-StructureV3's table step with end-to-end structure models does."""
    if not tables:
        return []
    contents = copy.deepcopy(ocr)
    for f in formulas:
        latex = f["rec_formula"]
        if not latex.startswith("$") or not latex.endswith("$"):
            latex = f"${latex}$"
        _box_entry(contents, [int(v) for v in f["dt_polys"]], f["dt_polys"], latex, 1)
    for img in imgs_in_doc:
        tag = f'<div style="text-align: center;"><img src="{img["path"]}" alt="Image" /></div>'
        _box_entry(contents, img["coordinate"], img["coordinate"], tag, img["score"])
    out = []
    for index, (box, table) in enumerate(tables):
        prediction = {
            "structure": list(table.structure),
            "bbox": [[v for point in cell for v in point] for cell in table.cells],
        }
        res = get_table_recognition_res(list(map(float, box)), prediction, contents, [], False)
        res["table_region_id"] = index
        res["neighbor_texts"] = ""
        out.append(res)
    return out

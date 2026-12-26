"""PaddleX's assembly on hand-made outputs (slow: importing PaddleX takes seconds)."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pytest

from schedocr.core.contracts import (
    FormulaOutput,
    LayoutOutput,
    Region,
    TableOutput,
    TaskOutput,
    TextDetOutput,
    TextLine,
    TextRecOutput,
)
from schedocr.core.ids import JobId, PageId, TaskId
from schedocr.core.jobs import Page, Task
from schedocr.core.kinds import TaskKind
from schedocr.workflow.base import NeedsTasks, PageDocument, PageOutputs, Role, figure_link

pytestmark = pytest.mark.slow

PAGE = Page(PageId("p"), JobId("j"), 0, 800, 600)


def _task(
    i: int, kind: TaskKind, box: tuple[int, int, int, int] | None = None, **attrs: object
) -> Task:
    return Task(TaskId(i), kind, PAGE.page_id, PAGE.job_id, 800, 600, box=box, attrs=attrs)


def _page(extra: Mapping[Task, TaskOutput] | None = None) -> PageOutputs:
    line1 = ((100, 100), (500, 100), (500, 130), (100, 130))
    line2 = ((100, 140), (450, 140), (450, 170), (100, 170))
    tasks_outputs: dict[Task, TaskOutput] = {
        _task(1, TaskKind.LAYOUT): LayoutOutput(
            (
                Region((90, 90, 520, 180), "text", 0.9),
                Region((90, 300, 520, 360), "formula", 0.9),
                Region((90, 400, 520, 450), "text", 0.9),  # no detected line: read whole
            )
        ),
        _task(2, TaskKind.TEXT_DET): TextDetOutput((TextLine(line1, 0.9), TextLine(line2, 0.9))),
        _task(3, TaskKind.TEXT_REC, (100, 100, 500, 130), polygon=line1): TextRecOutput(
            "First line of text.", 0.99
        ),
        _task(4, TaskKind.TEXT_REC, (100, 140, 450, 170), polygon=line2): TextRecOutput(
            "Second line.", 0.99
        ),
        _task(5, TaskKind.FORMULA, (90, 300, 520, 360)): FormulaOutput("E=mc^2", 6),
        **(extra or {}),
    }
    return PageOutputs(
        PAGE,
        {t.task_id: t for t in tasks_outputs},
        {t.task_id: o for t, o in tasks_outputs.items()},
    )


def test_a_page_is_assembled_and_asks_for_the_text_no_line_covers() -> None:
    from schedocr.workflow.ppstructure.assemble import ASSEMBLY_ATTR, PaddleXAssembler
    from schedocr.workflow.ppstructure.workflow import MASK_ATTR

    image = np.full((600, 800, 3), 255, dtype=np.uint8)
    assembler = PaddleXAssembler()
    first = assembler.assemble(_page(), image)
    assert isinstance(first, NeedsTasks)
    [request] = first.requests
    assert request.kind is TaskKind.TEXT_REC and request.attrs[ASSEMBLY_ATTR] is True
    # it is read from the page with formulas painted white, as the reference reads it
    assert request.attrs[MASK_ATTR] == ((90, 300, 520, 360),)

    answer = {
        _task(6, TaskKind.TEXT_REC, request.box, **{ASSEMBLY_ATTR: True}): TextRecOutput(
            "A paragraph read whole.", 0.95
        )
    }
    doc = assembler.assemble(_page(answer), image)
    assert isinstance(doc, PageDocument)
    md = doc.markdown
    assert (
        md.index("First line of text.") < md.index("E=mc^2") < md.index("A paragraph read whole.")
    )
    assert [b.label for b in doc.blocks] == ["text", "formula", "text"]


def test_the_final_attempt_assembles_with_what_it_has() -> None:
    from schedocr.workflow.ppstructure.assemble import PaddleXAssembler

    doc = PaddleXAssembler().assemble(_page(), np.full((600, 800, 3), 255, np.uint8), final=True)
    assert isinstance(doc, PageDocument) and "Second line." in doc.markdown


def test_a_table_region_that_got_no_task_takes_no_table_result() -> None:
    import itertools

    from schedocr.workflow.ppstructure.assemble import PaddleXAssembler
    from schedocr.workflow.ppstructure.workflow import PPStructureV3

    ids = itertools.count(1)

    def new_id() -> TaskId:
        return TaskId(next(ids))

    layout = Task(new_id(), TaskKind.LAYOUT, PAGE.page_id, PAGE.job_id, 800, 600)
    regions = LayoutOutput(
        (
            Region((100, 100, 100, 200), "table", 0.9),  # no width: no task
            Region((100, 300, 500, 400), "table", 0.9),
        )
    )
    children = PPStructureV3().children(layout, regions, new_id)
    assert [c.kind for c in children] == [TaskKind.TEXT_DET, TaskKind.TABLE]
    cell = ((0, 0), (400, 0), (400, 100), (0, 100))
    outputs: dict[TaskId, TaskOutput] = {layout.task_id: regions}
    for c in children:
        outputs[c.task_id] = (
            TextDetOutput(())
            if c.kind is TaskKind.TEXT_DET
            else TableOutput(("<tr>", "<td></td>", "</tr>"), (cell,))
        )
    tasks = {t.task_id: t for t in (layout, *children)}
    image = np.full((600, 800, 3), 255, np.uint8)
    doc = PaddleXAssembler().assemble(PageOutputs(PAGE, tasks, outputs), image, final=True)
    assert isinstance(doc, PageDocument)
    [block] = [b for b in doc.blocks if b.label == "table"]
    assert block.box == (100, 300, 500, 400) and "<td>" in block.content


def test_assembly_imports_no_paddle() -> None:
    # an assembly process must not pay Paddle's import nor touch the GPU (03-design §3.12)
    import subprocess
    import sys

    code = (
        "import sys, schedocr.workflow.ppstructure.assemble\n"
        "print(sorted(m for m in sys.modules if m.split('.')[0] == 'paddle'))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"


def test_a_figure_is_cut_from_the_page_and_named_as_the_markdown_links_it() -> None:
    import io

    from PIL import Image

    from schedocr.workflow.ppstructure.assemble import PaddleXAssembler

    page = _page()
    layout = next(t for t, task in page.tasks.items() if task.kind is TaskKind.LAYOUT)
    regions = page.outputs[layout]
    assert isinstance(regions, LayoutOutput)
    figure = Region((100, 480, 300, 580), "image", 0.9)
    outputs = {**page.outputs, layout: LayoutOutput((*regions.regions, figure))}
    image = np.full((600, 800, 3), 255, np.uint8)
    image[480:580, 100:300] = (0, 0, 255)  # red, as BGR
    doc = PaddleXAssembler().assemble(PageOutputs(PAGE, page.tasks, outputs), image, final=True)
    assert isinstance(doc, PageDocument)
    [(name, data)] = doc.images.items()  # and no crop of the formula, which nothing links to
    assert f'src="{figure_link(name)}"' in doc.markdown
    cut = Image.open(io.BytesIO(data))
    red, green, blue = cut.convert("RGB").getpixel((100, 50))  # type: ignore[misc]
    assert cut.size == (200, 100) and red > 240 and green < 15 and blue < 15
    assert {b.label: (b.role, b.image) for b in doc.blocks} == {
        "text": (Role.TEXT, None),
        "formula": (Role.FORMULA, None),
        "image": (Role.FIGURE, name),
    }

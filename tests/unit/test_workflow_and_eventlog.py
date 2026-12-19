from __future__ import annotations

import itertools
from pathlib import Path

from helpers import job
from schedocr.core.contracts import LayoutOutput, Region, TextDetOutput, TextLine
from schedocr.core.events import Ev, Event
from schedocr.core.ids import TaskId
from schedocr.core.kinds import TaskKind
from schedocr.eventlog import EventLog, read_events
from schedocr.workflow.base import workflows
from schedocr.workflow.ppstructure.workflow import MASK_ATTR, PPStructureV3


def _ids() -> itertools.count[int]:
    return itertools.count(1)


def test_a_page_starts_with_layout() -> None:
    j = job(pages=1)
    ids = _ids()
    [root] = PPStructureV3().start(j, j.pages[0], lambda: TaskId(next(ids)))
    assert root.kind is TaskKind.LAYOUT
    assert root.job_id == j.job_id and root.box is None


def test_layout_creates_detection_and_crops_and_detection_creates_lines() -> None:
    j = job()
    ids = _ids()
    new_id = lambda: TaskId(next(ids))  # noqa: E731
    wf = PPStructureV3()
    [layout] = wf.start(j, j.pages[0], new_id)
    regions = (
        Region((0, 0, 100, 50), "table", 0.9),
        Region((0, 60, 40, 80), "formula", 0.9),
        Region((0, 90, 100, 120), "text", 0.9),
    )
    det, table, formula = wf.children(layout, LayoutOutput(regions), new_id)
    assert [(k.kind, k.width, k.height, k.parent) for k in (det, table, formula)] == [
        (TaskKind.TEXT_DET, layout.width, layout.height, layout.task_id),
        (TaskKind.TABLE, 100, 50, layout.task_id),
        (TaskKind.FORMULA, 40, 20, layout.task_id),
    ]
    # the formula region is painted white in detection, tables and lines, not in formulas
    mask = ((0, 60, 40, 80),)
    assert det.attrs[MASK_ATTR] == mask and table.attrs[MASK_ATTR] == mask
    assert MASK_ATTR not in formula.attrs
    lines = wf.children(
        det, TextDetOutput((TextLine(((5, 5), (60, 5), (60, 25), (5, 25)), 1.0),)), new_id
    )
    assert lines[0].kind is TaskKind.TEXT_REC and lines[0].box == (5, 5, 60, 25)
    assert lines[0].attrs[MASK_ATTR] == mask
    assert wf.children(table, LayoutOutput(()), new_id) == []
    [plain_det] = wf.children(layout, LayoutOutput(()), new_id)
    assert plain_det.attrs == {}
    assert "ppstructure-v3" in workflows


def test_events_round_trip_through_the_log(tmp_path: Path) -> None:
    path = tmp_path / "events.jsonl"
    with EventLog(path, "r1") as log:
        log.write(Event(Ev.JOB_ARRIVED, 5, {"job": "j1", "pages": 2}))
        log.write(Event(Ev.PLACEMENT, 9, {"workers": {"w0": frozenset({"layout"})}}))
    records = list(read_events(path))
    assert records[0] == {"ev": "job_arrived", "ts_ns": 5, "run_id": "r1", "job": "j1", "pages": 2}
    assert [r["ts_ns"] for r in read_events(path, Ev.PLACEMENT)] == [9]
    assert records[1]["workers"] == {"w0": ["layout"]}


def test_inputs_are_cut_from_the_page() -> None:
    import numpy as np

    page = np.zeros((100, 200, 3), dtype=np.uint8)
    j = job()
    ids = _ids()
    new_id = lambda: TaskId(next(ids))  # noqa: E731
    wf = PPStructureV3()
    [layout] = wf.start(j, j.pages[0], new_id)
    assert wf.input_image(layout, page) is page
    regions = (Region((10, 20, 60, 50), "table", 1.0), Region((40, 30, 120, 45), "formula", 1.0))
    det, table, formula = wf.children(layout, LayoutOutput(regions), new_id)
    whole = wf.input_image(det, page)
    assert (whole[30:45, 40:120] == 255).all() and int(whole.sum()) == 255 * 3 * 15 * 80
    assert not page.any()  # the page itself is never painted
    crop = wf.input_image(table, page)
    assert crop.shape == (30, 50, 3) and (crop[10:25, 30:] == 255).all() and not crop[:10].any()
    assert not wf.input_image(formula, page).any()
    quad = ((10, 10), (110, 10), (110, 40), (10, 40))
    [line] = wf.children(det, TextDetOutput((TextLine(quad, 1.0),)), new_id)
    out = wf.input_image(line, page)
    assert out.shape == (30, 100, 3)
    assert out[25, 40:].min() == 255 and out[5].max() == 0 and out[25, :25].max() == 0


def test_regions_and_lines_with_nothing_inside_the_page_get_no_task() -> None:
    import numpy as np

    j = job()
    ids = _ids()
    new_id = lambda: TaskId(next(ids))  # noqa: E731
    wf = PPStructureV3()
    [layout] = wf.start(j, j.pages[0], new_id)
    w, h = layout.width, layout.height
    regions = (
        Region((w, 0, w + 30, 20), "table", 0.9),  # right of the page
        Region((5, 5, 5, 40), "formula", 0.9),  # no width
        Region((w - 10, h - 10, w + 50, h + 50), "table", 0.9),  # partly outside: cut
    )
    det, table = wf.children(layout, LayoutOutput(regions), new_id)
    assert det.kind is TaskKind.TEXT_DET
    assert table.box == (w - 10, h - 10, w, h) and (table.width, table.height) == (10, 10)
    flat = ((5, 5), (60, 5), (60, 5), (5, 5))  # no height
    outside = ((-40, -40), (-10, -40), (-10, -20), (-40, -20))
    good = ((5, 5), (60, 5), (60, 25), (5, 25))
    lines = wf.children(
        det, TextDetOutput(tuple(TextLine(q, 1.0) for q in (flat, outside, good))), new_id
    )
    assert [line.attrs["polygon"] for line in lines] == [good]
    page = np.zeros((h, w, 3), dtype=np.uint8)
    for task in (table, *lines):
        assert wf.input_image(task, page).size > 0


def test_each_event_is_in_the_file_as_soon_as_it_is_written(tmp_path: Path) -> None:
    path = tmp_path / "events.jsonl"
    with EventLog(path, "r1") as log:
        log.write(Event(Ev.RUN_START, 0))
        assert path.read_text().count("\n") == 1  # before the log is closed


def test_a_text_line_task_has_the_size_of_its_recognizer_input() -> None:
    # the planner sizes batches by the task's width and height: they must be those of the
    # crop the worker cuts, turned when vertical, not the line's bounding box
    import numpy as np

    page = np.zeros((400, 400, 3), dtype=np.uint8)
    j = job()
    ids = _ids()
    new_id = lambda: TaskId(next(ids))  # noqa: E731
    wf = PPStructureV3()
    [layout] = wf.start(j, j.pages[0], new_id)
    [det] = wf.children(layout, LayoutOutput(()), new_id)
    vertical = ((10, 10), (40, 10), (40, 310), (10, 310))  # 30 x 300: turned
    tilted = ((10, 100), (200, 140), (195, 165), (5, 125))  # bounding box 195 x 65
    lines = wf.children(
        det, TextDetOutput(tuple(TextLine(q, 1.0) for q in (vertical, tilted))), new_id
    )
    for line in lines:
        h, w = wf.input_image(line, page).shape[:2]
        assert (line.width, line.height) == (w, h)
    assert (lines[0].width, lines[0].height) == (300, 30)


def test_a_crop_turns_at_paddleocr_s_ratio_of_one_and_a_half() -> None:
    # PaddleOCR's get_rotate_crop_image: height / width >= 1.5 turns the crop
    from schedocr.workflow.ppstructure.geometry import turned

    assert turned(20, 30) and not turned(20, 29)

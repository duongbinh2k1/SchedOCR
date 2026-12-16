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
from schedocr.workflow.ppstructure.workflow import PPStructureV3


def _ids() -> itertools.count[int]:
    return itertools.count(1)


def test_a_page_starts_with_layout_and_text_detection() -> None:
    j = job(pages=1)
    ids = _ids()
    roots = PPStructureV3().start(j, j.pages[0], lambda: TaskId(next(ids)))
    assert [t.kind for t in roots] == [TaskKind.LAYOUT, TaskKind.TEXT_DET]
    assert all(t.deadline_ns == j.deadline_ns and t.box is None for t in roots)


def test_layout_creates_table_and_formula_crops_and_detection_creates_lines() -> None:
    j = job()
    ids = _ids()
    new_id = lambda: TaskId(next(ids))  # noqa: E731
    wf = PPStructureV3()
    layout, det = wf.start(j, j.pages[0], new_id)
    regions = (
        Region((0, 0, 100, 50), "table", 0.9),
        Region((0, 60, 40, 80), "formula", 0.9),
        Region((0, 90, 100, 120), "text", 0.9),
    )
    kids = wf.children(layout, LayoutOutput(regions), new_id)
    assert [(k.kind, k.width, k.height, k.parent) for k in kids] == [
        (TaskKind.TABLE, 100, 50, layout.task_id),
        (TaskKind.FORMULA, 40, 20, layout.task_id),
    ]
    lines = wf.children(
        det, TextDetOutput((TextLine(((5, 5), (60, 5), (60, 25), (5, 25)), 1.0),)), new_id
    )
    assert lines[0].kind is TaskKind.TEXT_REC and lines[0].box == (5, 5, 60, 25)
    assert wf.children(kids[0], LayoutOutput(()), new_id) == []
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

    page = np.arange(100 * 200 * 3, dtype=np.uint8).reshape(100, 200, 3)
    j = job()
    ids = _ids()
    wf = PPStructureV3()
    layout, det = wf.start(j, j.pages[0], lambda: TaskId(next(ids)))
    assert wf.input_image(layout, page) is page
    [table] = wf.children(
        layout, LayoutOutput((Region((10, 20, 60, 50), "table", 1.0),)), lambda: TaskId(next(ids))
    )
    assert wf.input_image(table, page).shape == (30, 50, 3)
    quad = ((10, 10), (110, 10), (110, 40), (10, 40))
    [line] = wf.children(det, TextDetOutput((TextLine(quad, 1.0),)), lambda: TaskId(next(ids)))
    assert wf.input_image(line, page).shape == (30, 100, 3)

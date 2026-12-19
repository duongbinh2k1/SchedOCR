"""Profiling inputs come from every level of the workflow (layout, then its children, then
theirs), without running leaf kinds more than needed."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

import fakes
from schedocr.config.loader import load_catalog
from schedocr.core.commands import Command, Result, Run
from schedocr.core.ids import WorkerId
from schedocr.core.kinds import TaskKind
from schedocr.profiling.inputs import LEAF_AFTER, collect_tasks
from schedocr.worker.worker import Worker
from schedocr.workflow.ppstructure.workflow import PPStructureV3


class CountingWorker(Worker):
    """Records the kind of every batch it runs."""

    runs: list[TaskKind]

    def handle(self, command: Command) -> Result:
        if isinstance(command, Run):
            self.runs.append(command.model.kind)
        return super().handle(command)


def test_tasks_of_every_kind_are_collected(tmp_path: Path) -> None:
    cat = load_catalog(fakes.fake_catalog(tmp_path / "models.yaml"))
    paths = []
    for i in range(4):
        path = tmp_path / f"page{i}.png"
        cv2.imwrite(str(path), np.full((120, 100, 3), 255, np.uint8))
        paths.append(path)
    worker = CountingWorker(WorkerId("w"), fakes.FakeRuntime(), cat.models, PPStructureV3())
    worker.runs = []
    workflow = PPStructureV3()
    tasks, read = collect_tasks(worker, workflow, cat.use, paths, min_pages=4, min_per_kind=1)
    assert read == 4
    # per page: a layout, a det, a table, a formula; two text lines from the det
    counts = {k: len(v) for k, v in tasks.items()}
    assert counts == {TaskKind.LAYOUT: 4, TaskKind.TEXT_DET: 4, TaskKind.TABLE: 4,
                      TaskKind.FORMULA: 4, TaskKind.TEXT_REC: 8}  # fmt: skip
    # parents run on every input; leaves only until they show they have no children
    assert worker.runs.count(TaskKind.LAYOUT) == 4 and worker.runs.count(TaskKind.TEXT_DET) == 4
    assert worker.runs.count(TaskKind.FORMULA) == LEAF_AFTER
    assert worker.runs.count(TaskKind.TEXT_REC) == LEAF_AFTER


def test_a_profiling_session_loads_its_plugins_and_builds_their_runtime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import importlib

    from schedocr.profiling import session

    imported: list[str] = []
    real = importlib.import_module
    monkeypatch.setattr(session.importlib, "import_module", lambda m: imported.append(m) or real(m))
    cfg = session.SessionConfig(
        catalog=fakes.fake_catalog(tmp_path / "models.yaml"),
        pages=tmp_path,
        out=tmp_path / "p.yaml",
        gpu="none",
        runtime="fake",
        plugins=("fakes",),
    )
    _, _, runtime = session._start(cfg)
    assert imported[-1] == "fakes" and isinstance(runtime, fakes.FakeRuntime)
    assert runtime.budget is not None  # configured before any model loads

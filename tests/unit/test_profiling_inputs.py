"""Profiling inputs come from every level of the workflow (layout, then its children, then
theirs), without running leaf kinds more than needed."""

from __future__ import annotations

import json
from pathlib import Path
from types import ModuleType

import cv2
import numpy as np
import pytest

import fakes
from helpers import profile
from schedocr.config.loader import load_catalog
from schedocr.core.commands import Command, Result, Run
from schedocr.core.ids import WorkerId
from schedocr.core.kinds import ModelKey, TaskKind
from schedocr.core.profile import ProfileSet
from schedocr.profiling.build import ModelReport
from schedocr.profiling.fit import CostFit
from schedocr.profiling.inputs import LEAF_AFTER, collect_tasks
from schedocr.profiling.measure import LoadSample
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

    def spy(name: str) -> ModuleType:
        imported.append(name)
        return real(name)

    monkeypatch.setattr(importlib, "import_module", spy)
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


def _report(model: ModelKey, load_ns: int) -> ModelReport:
    fit = CostFit(0.0, 0.0, 0.0, 0.0, 0.0)
    return ModelReport(model, (LoadSample(load_ns, 1, 100),), (), fit, fit)


def test_profiling_some_kinds_updates_them_in_the_existing_profile(tmp_path: Path) -> None:
    from schedocr.config.loader import load_profiles, save_profiles
    from schedocr.profiling import session

    out = tmp_path / "p.yaml"
    old = [profile(k, "old") for k in (TaskKind.FORMULA, TaskKind.LAYOUT)]
    save_profiles(ProfileSet("gpu", 777, old), out, "first run")
    session.save_samples([_report(p.model, 1) for p in old], session.samples_path(out))
    new = profile(TaskKind.FORMULA, "new")
    session._update(out, [new], [_report(new.model, 2)], "second run")
    updated = load_profiles(out)
    assert updated.context_bytes == 777  # measured after every model ran: kept
    assert sorted(str(p.model) for p in updated) == ["formula/new", "layout/old"]
    samples = session.samples_path(out).read_text().splitlines()
    assert sorted(json.loads(s)["model"] for s in samples) == ["formula/new", "layout/old"]


def test_profiling_some_kinds_needs_a_profile_to_update(tmp_path: Path) -> None:
    from schedocr.profiling import session

    cfg = session.SessionConfig(
        catalog=fakes.fake_catalog(tmp_path / "models.yaml"),
        pages=tmp_path,
        out=tmp_path / "missing.yaml",
        gpu="none",
        runtime="fake",
        kinds=(TaskKind.FORMULA,),
    )
    with pytest.raises(FileNotFoundError, match="updates an existing profile"):
        session.run_session(cfg)


def test_profiling_some_kinds_keeps_to_the_profile_s_gpu(tmp_path: Path) -> None:
    from schedocr.config.loader import save_profiles
    from schedocr.profiling import session

    out = tmp_path / "p.yaml"
    save_profiles(ProfileSet("gpu A", 1, [profile(TaskKind.FORMULA)]), out, "first run")
    cfg = session.SessionConfig(
        catalog=fakes.fake_catalog(tmp_path / "models.yaml"),
        pages=tmp_path,
        out=out,
        gpu="gpu B",
        runtime="fake",
        kinds=(TaskKind.FORMULA,),
    )
    with pytest.raises(ValueError, match="labelled 'gpu A', not --gpu 'gpu B'"):
        session.run_session(cfg)


def test_a_kind_with_no_input_is_named_before_any_model_is_measured() -> None:
    from schedocr.profiling import session

    tasks = {TaskKind.LAYOUT: [object()], TaskKind.TABLE: []}
    with pytest.raises(ValueError, match="no input for formula, table in 7 pages"):
        session._check_inputs(tasks, [TaskKind.LAYOUT, TaskKind.TABLE, TaskKind.FORMULA], 7)  # type: ignore[arg-type]


def test_context_only_checks_its_profile_before_measuring(tmp_path: Path) -> None:
    from typer.testing import CliRunner

    from schedocr.cli import app

    missing = tmp_path / "none.yaml"
    result = CliRunner().invoke(
        app, ["profile", str(missing), "--pages", str(tmp_path), "--context-only"]
    )
    assert result.exit_code != 0 and "updates an existing profile" in str(result.exception)


def test_an_unknown_kind_is_a_usage_error() -> None:
    from typer.testing import CliRunner

    from schedocr.cli import app

    result = CliRunner().invoke(app, ["profile", "unused.yaml", "--pages", ".", "--kind", "tabel"])
    assert result.exit_code == 2 and "known:" in result.output


def test_a_session_stops_on_a_kind_with_no_input_before_measuring_anything(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from schedocr.profiling import session

    monkeypatch.setattr(session, "page_paths", lambda *a: [])
    monkeypatch.setattr(session, "collect_tasks", lambda *a, **k: ({TaskKind.LAYOUT: []}, 3))
    monkeypatch.setattr(session, "profile_model", lambda *a, **k: pytest.fail("measured"))
    cfg = session.SessionConfig(
        catalog=fakes.fake_catalog(tmp_path / "models.yaml"),
        pages=tmp_path,
        out=tmp_path / "p.yaml",
        gpu="none",
        runtime="fake",
    )
    with pytest.raises(ValueError, match=r"no input for .*layout.* in 3 pages"):
        session.run_session(cfg)


def test_a_new_profile_may_go_to_a_new_folder(tmp_path: Path) -> None:
    from schedocr.profiling import session

    out = tmp_path / "new" / "p.yaml"
    session._save(ProfileSet("g", 1, []), out, "s", [])
    assert out.exists() and session.samples_path(out).exists()
    assert not list(out.parent.glob("*.partial"))

from __future__ import annotations

import itertools

import numpy as np
import pytest

import fakes
from schedocr.config.loader import ModelEntry
from schedocr.core.commands import Evict, Evicted, Load, Loaded, LoadOom, Run, RunDone, RunOom
from schedocr.core.contracts import FormulaOutput
from schedocr.core.ids import JobId, PageId, TaskId, WorkerId
from schedocr.core.jobs import Task
from schedocr.core.kinds import ModelKey, TaskKind
from schedocr.worker.worker import Worker
from schedocr.workflow.ppstructure.workflow import PPStructureV3

W = WorkerId("w0")
F = ModelKey(TaskKind.FORMULA, "fake")
PAGE = PageId("p0")


def _worker(fits: int = 4) -> tuple[Worker, fakes.FakeRuntime]:
    runtime = fakes.FakeRuntime()
    models = {F: ModelEntry(F, "fake-formula", "fake", {"weights": 100, "fits": fits})}
    ticks = itertools.count(0, 10)
    worker = Worker(W, runtime, models, PPStructureV3(), clock=lambda: next(ticks))
    worker.put_page(PAGE, np.zeros((100, 200, 3), dtype=np.uint8))
    return worker, runtime


def _formula(i: int, width: int) -> Task:
    return Task(TaskId(i), TaskKind.FORMULA, PAGE, JobId("j"), width, 20, box=(0, 0, width, 20))


def test_a_loaded_model_runs_crops_of_its_page_and_reports_timing() -> None:
    worker, _ = _worker()
    loaded = worker.handle(Load(W, F))
    assert isinstance(loaded, Loaded) and loaded.weights_bytes == 100
    done = worker.handle(Run(W, F, (_formula(1, 30), _formula(2, 50))))
    assert isinstance(done, RunDone)
    assert done.outputs == {
        TaskId(1): FormulaOutput("x" * 30, 30),
        TaskId(2): FormulaOutput("x" * 50, 50),
    }
    assert done.timing.wall_ns == done.timing.compute_ns + done.timing.input_ns > 0
    assert done.peak_bytes == 100 and done.reserved_peak_bytes == 100


def test_an_oom_is_reported_and_the_model_stays_loaded() -> None:
    worker, runtime = _worker(fits=1)
    worker.handle(Load(W, F))
    tasks = (_formula(1, 30), _formula(2, 30))
    assert worker.handle(Run(W, F, tasks)) == RunOom(W, F, tasks)
    assert runtime.releases == 1 and F in worker.loaded
    assert not runtime.released_while_handling
    assert isinstance(worker.handle(Run(W, F, tasks[:1])), RunDone)


def test_a_load_that_runs_out_of_memory_leaves_nothing_loaded() -> None:
    runtime = fakes.FakeRuntime()
    options = {"weights": 100, "load_oom_above": -1}
    models = {F: ModelEntry(F, "fake-formula", "fake", options)}
    worker = Worker(W, runtime, models, PPStructureV3())
    assert worker.handle(Load(W, F)) == LoadOom(W, F)
    assert runtime.used == 0 and runtime.releases == 1 and F not in worker.loaded
    assert not runtime.released_while_handling


def test_evicting_frees_the_model_and_returns_memory() -> None:
    worker, runtime = _worker()
    worker.handle(Load(W, F))
    assert isinstance(worker.handle(Evict(W, F)), Evicted)
    assert worker.loaded == frozenset() and runtime.used == 0 and runtime.releases == 1


def test_commands_that_make_no_sense_are_refused() -> None:
    worker, _ = _worker()
    with pytest.raises(ValueError, match="not loaded"):
        worker.handle(Run(W, F, (_formula(1, 30),)))
    worker.handle(Load(W, F))
    with pytest.raises(ValueError, match="already loaded"):
        worker.handle(Load(W, F))
    with pytest.raises(ValueError, match="never sent"):
        worker.handle(
            Run(W, F, (Task(TaskId(3), TaskKind.FORMULA, PageId("x"), JobId("j"), 5, 5),))
        )
    with pytest.raises(ValueError, match="is for"):
        worker.handle(Load(WorkerId("w1"), F))
    worker.drop_page(PAGE)
    with pytest.raises(ValueError, match="never sent"):
        worker.handle(Run(W, F, (_formula(1, 30),)))


def test_a_warm_up_leaves_nothing_loaded() -> None:
    worker, runtime = _worker()
    worker.warm_up(F)
    assert worker.loaded == frozenset() and runtime.used == 0 and runtime.releases == 1
    worker.handle(Load(W, F))
    with pytest.raises(RuntimeError, match="before loading"):
        worker.warm_up(F)

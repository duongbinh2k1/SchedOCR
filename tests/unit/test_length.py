"""Output-length prediction (03-design §3.8): hints, the model, fitting, batching."""

from __future__ import annotations

import itertools
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from helpers import job, profile
from schedocr.config.loader import load_profiles, save_profiles
from schedocr.core.contracts import LayoutOutput, Region
from schedocr.core.ids import JobId, PageId, TaskId
from schedocr.core.jobs import Task
from schedocr.core.kinds import ModelKey, TaskKind
from schedocr.core.profile import OutputModel, ProfileSet
from schedocr.planner.policies import BasicOom, MemoryAwareBatch
from schedocr.profiling.length import Item, fit_length
from schedocr.workflow.ppstructure.workflow import PPStructureV3

F = ModelKey(TaskKind.FORMULA, "m")
BY_COMPONENTS = OutputModel(0.0, {"log1p_ink_components": 1.0})  # tokens = 1 + components


def formula(i: int, components: float) -> Task:
    return Task(TaskId(i), TaskKind.FORMULA, PageId("p"), JobId("j"), 0, 100, 20,
                hints=(("ink_components", components),))  # fmt: skip


def test_the_model_predicts_from_size_and_hints() -> None:
    assert BY_COMPONENTS.predict(100, 20, (("ink_components", 9.0),)) == pytest.approx(10.0)
    assert BY_COMPONENTS.predict(100, 20) == pytest.approx(1.0)  # a missing hint counts as 0
    sized = OutputModel(math.log(2), {"log_width": 1.0})
    assert sized.predict(50, 10) == pytest.approx(100.0)


def test_profiles_keep_their_output_model(tmp_path: Path) -> None:
    profiles = ProfileSet("t", 0, [replace(profile(TaskKind.FORMULA, "m"), output=BY_COMPONENTS)])
    save_profiles(profiles, tmp_path / "p.yaml", "test")
    assert load_profiles(tmp_path / "p.yaml")[F].output == BY_COMPONENTS


def test_fitting_recovers_how_length_follows_the_hints() -> None:
    rng = np.random.default_rng(0)
    items = []
    for _ in range(200):
        c = float(rng.integers(1, 200))
        tokens = int(3 * c * math.exp(rng.normal(0, 0.1)))
        items.append(Item(int(rng.integers(50, 800)), int(rng.integers(20, 200)),
                          {"ink_components": c}, tokens))  # fmt: skip
    fit = fit_length(items)
    assert fit.spearman > 0.95 and fit.median_rel_err < 0.15
    assert fit.model.coef["log1p_ink_components"] == pytest.approx(1.0, abs=0.1)
    with pytest.raises(ValueError, match="too few"):
        fit_length(items[:5])


def test_length_aware_batches_group_similar_predicted_lengths() -> None:
    profiles = ProfileSet("t", 0, [replace(profile(TaskKind.FORMULA, "m", max_batch=2),
                                           output=BY_COMPONENTS)])  # fmt: skip
    head, long, short = formula(1, 5), formula(2, 300), formula(3, 6)
    by_length = MemoryAwareBatch(profiles, by_length=True)
    batch = by_length.select(F, [head, long, short], room=10**9, oom=BasicOom())
    assert [t.task_id for t in batch] == [1, 3]
    # without length awareness, all three are the same size: queue order decides
    plain = MemoryAwareBatch(profiles).select(F, [head, long, short], room=10**9, oom=BasicOom())
    assert [t.task_id for t in plain] == [1, 2]


def test_formula_regions_get_ink_hints_that_their_tasks_carry() -> None:
    page = np.full((200, 300, 3), 255, np.uint8)
    for x in range(20, 200, 20):  # 9 separate marks
        page[50:60, x : x + 8] = 0
    wf = PPStructureV3()
    j = job(size=300)
    ids = itertools.count(1)
    [layout] = wf.start(j, j.pages[0], lambda: TaskId(next(ids)))
    out = LayoutOutput(
        (Region((10, 40, 220, 70), "formula", 0.9), Region((0, 0, 50, 20), "text", 0.9))
    )
    annotated = wf.annotate(layout, out, page)
    assert isinstance(annotated, LayoutOutput)
    hints = dict(annotated.regions[0].hints)
    assert hints["ink_components"] == 9 and 0 < hints["ink_share"] < 1
    assert annotated.regions[1].hints == ()
    [formula_task] = [t for t in wf.children(layout, annotated, lambda: TaskId(next(ids)))
                      if t.kind is TaskKind.FORMULA]  # fmt: skip
    assert dict(formula_task.hints) == hints

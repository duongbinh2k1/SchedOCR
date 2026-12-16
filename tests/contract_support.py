"""Runs adapter contract checks in a fresh process each, since a runtime's budget is set
once per process. Model weights come from ``$SCHEDOCR_MODEL_DIR`` (default ``./models``)."""

from __future__ import annotations

import multiprocessing as mp
import os
from pathlib import Path

import cv2
import numpy as np

from schedocr.config.loader import load_catalog
from schedocr.core.contracts import Image, TaskInput
from schedocr.core.ids import JobId, PageId, TaskId
from schedocr.core.jobs import Task
from schedocr.core.kinds import ModelKey, TaskKind
from schedocr.core.units import GIB
from schedocr.models.base import ModelAdapter, build_adapter
from schedocr.runtime.base import Runtime, runtimes
from schedocr.runtime.budget import BudgetSplit

CATALOG = Path("configs/models.yaml")
CONTEXT_BYTES = 300 * 1024**2  # generous: outside-allocator memory is ~200-230 MiB


def model_dir() -> Path:
    return Path(os.environ.get("SCHEDOCR_MODEL_DIR", "models"))


def text_image(text: str, height: int, width: int, scale: float = 1.0) -> Image:
    image = np.full((height, width, 3), 255, dtype=np.uint8)
    cv2.putText(image, text, (10, height // 2 + 10), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 2)
    return image


def sample_inputs(kind: TaskKind, n: int, scale: int = 1) -> list[TaskInput]:
    shapes = {
        TaskKind.LAYOUT: (1400, 1000),
        TaskKind.TEXT_DET: (1400, 1000),
        TaskKind.TEXT_REC: (48, 400),
        TaskKind.TABLE: (300, 600),
        TaskKind.FORMULA: (80, 400),
    }
    h, w = shapes[kind]
    h, w = h * scale, w * scale
    image = text_image("x = a + b", h, w, scale=1.5 * scale)
    return [
        TaskInput(
            Task(TaskId(i), kind, PageId("p"), JobId("j"), 0, w, h),
            image,
        )
        for i in range(n)
    ]


def _setup(key: str, budget_gib: float | None) -> tuple[ModelAdapter, Runtime]:
    catalog = load_catalog(CATALOG)
    entry = catalog.models[ModelKey.parse(key)]
    import schedocr.models.paddle
    import schedocr.runtime.paddle  # noqa: F401 - registers the runtime

    runtime = runtimes.get(entry.runtime)(device_index=0, model_dir=model_dir().resolve())
    budget = None if budget_gib is None else BudgetSplit(round(budget_gib * GIB), CONTEXT_BYTES)
    runtime.configure(budget)
    return build_adapter(entry.adapter, entry.options), runtime


def _contract(key: str) -> list[str]:
    from schedocr.models.contract import check_adapter

    adapter, runtime = _setup(key, budget_gib=None)
    n = min(2, adapter_max_batch(key))
    return check_adapter(adapter, runtime, sample_inputs(ModelKey.parse(key).kind, n))


def _oom(key: str, budget_gib: float, n: int, scale: int) -> list[str]:
    from schedocr.models.contract import check_oom_recovery

    adapter, runtime = _setup(key, budget_gib)
    kind = ModelKey.parse(key).kind
    return check_oom_recovery(
        adapter,
        runtime,
        too_big=sample_inputs(kind, n, scale),
        small=sample_inputs(kind, 1),
    )


def adapter_max_batch(key: str) -> int:
    options = load_catalog(CATALOG).models[ModelKey.parse(key)].options
    return int(options.get("max_batch", 1))


def in_fresh_process(fn_name: str, *args: object) -> list[str]:
    ctx = mp.get_context("spawn")
    pool = ctx.Pool(1)
    try:
        result: list[str] = pool.apply(globals()[fn_name], args)
    finally:
        pool.close()  # let the child exit by itself; terminate() makes Paddle print a trace
        pool.join()
    return result

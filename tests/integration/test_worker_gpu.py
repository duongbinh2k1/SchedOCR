"""A worker on the real Paddle runtime parses a synthetic page: layout and text detection on
the page, recognition on the detected lines (needs the GPU and the weights)."""

from __future__ import annotations

import itertools
import multiprocessing as mp

import cv2
import numpy as np
import pytest

from contract_support import CATALOG, CONTEXT_BYTES, model_dir

pytestmark = pytest.mark.gpu

TEXT = "HELLO WORLD"


def _page() -> np.ndarray:
    page = np.full((1400, 1000, 3), 255, dtype=np.uint8)
    cv2.putText(page, TEXT, (100, 300), cv2.FONT_HERSHEY_SIMPLEX, 2.5, (0, 0, 0), 5)
    return page


def _parse() -> list[str]:
    from schedocr.plugins import load_builtin

    load_builtin()
    from schedocr.config.loader import load_catalog
    from schedocr.core.commands import Load, Run, RunDone
    from schedocr.core.contracts import LayoutOutput, TextRecOutput
    from schedocr.core.ids import JobId, PageId, TaskId, WorkerId
    from schedocr.core.jobs import Job, Page
    from schedocr.core.kinds import TaskKind
    from schedocr.core.units import GIB
    from schedocr.runtime.budget import BudgetSplit
    from schedocr.runtime.paddle import PaddleRuntime
    from schedocr.worker.worker import Worker
    from schedocr.workflow.ppstructure.workflow import PPStructureV3

    catalog = load_catalog(CATALOG)
    runtime = PaddleRuntime(0, model_dir().resolve())
    runtime.configure(BudgetSplit(4 * GIB, CONTEXT_BYTES))
    w = WorkerId("w0")
    workflow = PPStructureV3()
    worker = Worker(w, runtime, catalog.models, workflow)
    page = Page(PageId("p0"), JobId("j0"), 0, 1000, 1400)
    job = Job.arrive(JobId("j0"), (page,), 0)
    worker.put_page(page.page_id, _page())
    ids = itertools.count(1)
    new_id = lambda: TaskId(next(ids))  # noqa: E731

    texts: list[str] = []
    [layout] = workflow.start(job, page, new_id)
    [det] = workflow.children(layout, LayoutOutput(()), new_id)  # no regions: nothing painted
    det_model = catalog.use[TaskKind.TEXT_DET]
    rec_model = catalog.use[TaskKind.TEXT_REC]
    worker.handle(Load(w, det_model))
    done = worker.handle(Run(w, det_model, (det,)))
    assert isinstance(done, RunDone)
    lines = workflow.children(det, done.outputs[det.task_id], new_id)
    worker.handle(Load(w, rec_model))
    done = worker.handle(Run(w, rec_model, tuple(lines)))
    assert isinstance(done, RunDone)
    for out in done.outputs.values():
        assert isinstance(out, TextRecOutput)
        texts.append(out.text)
    return texts


def test_a_worker_reads_the_text_of_a_page() -> None:
    pool = mp.get_context("spawn").Pool(1)
    try:
        texts = pool.apply(_parse)
    finally:
        pool.close()
        pool.join()
    assert any(TEXT in t.upper() for t in texts), texts

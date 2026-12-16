"""The node with a Paddle worker process parses real pages end to end (GPU, weights, data)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from contract_support import CATALOG, model_dir
from schedocr.config.loader import load_catalog, load_profiles
from schedocr.core.contracts import TextRecOutput
from schedocr.core.events import Ev
from schedocr.core.ids import JobId, PageId, WorkerId
from schedocr.core.jobs import Job, Page
from schedocr.core.units import GIB
from schedocr.eventlog import EventLog, read_events
from schedocr.node.loop import Arrival, Node, PageImages
from schedocr.node.pool import ProcessPool
from schedocr.planner.planner import FinishedPage, Planner, WorkerSpec
from schedocr.planner.policies import make_policies
from schedocr.runtime.budget import BudgetSplit
from schedocr.worker.process import WorkerConfig
from schedocr.workflow.ppstructure.workflow import PPStructureV3

pytestmark = pytest.mark.gpu

PAGES = Path("data/omnidocbench/images")
PROFILE = Path("configs/profiles/rtx5060ti_20261216.yaml")
BUDGET = 4 * GIB


def _read(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    assert image is not None
    return np.asarray(image, dtype=np.uint8)


def test_the_node_parses_real_pages_on_a_4_gib_worker(tmp_path: Path) -> None:
    if not PAGES.is_dir():
        pytest.skip("OmniDocBench images not available")
    paths = sorted(PAGES.iterdir())[:3]
    pages = [
        Page(PageId(f"p{i}"), JobId(f"j{i}"), 0, *_read(p).shape[1::-1])
        for i, p in enumerate(paths)
    ]
    by_page = dict(zip((p.page_id for p in pages), paths, strict=True))
    profiles = load_profiles(PROFILE)
    catalog = load_catalog(CATALOG)
    w = WorkerId("w0")
    planner = Planner(
        PPStructureV3(),
        profiles,
        catalog.use,
        [WorkerSpec(w, BUDGET)],
        make_policies(profiles, "fifo", "fixed", "lru"),
    )
    pool = ProcessPool(
        [
            WorkerConfig(
                w,
                "",
                CATALOG,
                BudgetSplit(BUDGET, profiles.context_bytes),
                model_dir=model_dir().resolve(),
            )
        ]
    )
    finished: list[FinishedPage] = []
    arrivals = [Arrival(0, Job.arrive(p.job_id, (p,), 0)) for p in pages]
    try:
        with EventLog(tmp_path / "events.jsonl", "gpu") as log:
            node = Node(
                planner, pool, PageImages(lambda p: _read(by_page[p.page_id])), finished.append, log
            )
            node.run(arrivals)
    finally:
        pool.close()
    assert len(finished) == 3
    for page in finished:
        texts = [o.text for o in page.outputs.values() if isinstance(o, TextRecOutput)]
        assert sum(len(t) for t in texts) > 50, page.page.page_id
    events = tmp_path / "events.jsonl"
    batches = list(read_events(events, Ev.BATCH_DONE))
    print(f"{len(batches)} batches, run took {max(e['ts_ns'] for e in batches) / 1e9:.1f} s")
    assert len(list(read_events(events, Ev.JOB_DONE))) == 3
    assert not list(read_events(events, Ev.OOM, Ev.JOB_FAILED))

from __future__ import annotations

from pathlib import Path

import numpy as np

import fakes
from helpers import job, profile
from schedocr.config.loader import load_catalog
from schedocr.core.events import Ev
from schedocr.core.ids import WorkerId
from schedocr.core.jobs import Page
from schedocr.core.kinds import TaskKind
from schedocr.core.profile import ProfileSet
from schedocr.eventlog import EventLog, read_events
from schedocr.node.loop import Arrival, Node, PageImages
from schedocr.node.pool import InProcessPool, WorkerPool
from schedocr.planner.planner import FinishedPage, Planner, WorkerSpec
from schedocr.planner.policies import make_policies
from schedocr.worker.worker import Worker
from schedocr.workflow.ppstructure.workflow import PPStructureV3

PROFILES = ProfileSet("test", 50, [profile(k, "fake", max_batch=4) for k in TaskKind])


def blank(page: Page) -> np.ndarray:
    return np.full((page.height, page.width, 3), 255, dtype=np.uint8)


def make_planner(catalog: Path, workers: list[WorkerId], residency: str = "lru") -> Planner:
    cat = load_catalog(catalog)
    specs = [WorkerSpec(w, 1000) for w in workers]
    policies = make_policies(PROFILES, "fifo", "fixed", residency)
    return Planner(PPStructureV3(), PROFILES, cat.use, specs, policies)


def run(pool: WorkerPool, catalog: Path, log: Path, jobs: int = 3) -> list[FinishedPage]:
    finished: list[FinishedPage] = []
    planner = make_planner(catalog, list(pool.workers))
    arrivals = [Arrival(i * 1_000_000, job(f"j{i}", pages=2, size=200)) for i in range(jobs)]
    with EventLog(log, "test") as events:
        Node(planner, pool, PageImages(blank), finished.append, events).run(arrivals)
    return finished


def test_the_node_runs_jobs_to_completion_and_logs_them(tmp_path: Path) -> None:
    catalog = fakes.fake_catalog(tmp_path / "models.yaml")
    cat = load_catalog(catalog)
    worker = Worker(WorkerId("w0"), fakes.FakeRuntime(), cat.models, PPStructureV3())
    finished = run(InProcessPool([worker]), catalog, tmp_path / "events.jsonl")
    assert sorted(str(p.page.page_id) for p in finished) == [
        f"j{i}-p{k}" for i in range(3) for k in range(2)
    ]
    assert all(len(p.outputs) == 6 for p in finished)  # layout, det, table, formula, 2 lines
    done = read_events(tmp_path / "events.jsonl", Ev.JOB_DONE)
    assert [e["job"] for e in done] == ["j0", "j1", "j2"]
    [end] = read_events(tmp_path / "events.jsonl", Ev.RUN_END)
    assert end["ts_ns"] > 0


def test_each_page_image_is_sent_once_and_dropped_after(tmp_path: Path) -> None:
    catalog = fakes.fake_catalog(tmp_path / "models.yaml")
    cat = load_catalog(catalog)
    worker = Worker(WorkerId("w0"), fakes.FakeRuntime(), cat.models, PPStructureV3())
    sent: list[str] = []
    put_page = worker.put_page

    def spy(page_id, image):  # type: ignore[no-untyped-def]
        sent.append(page_id)
        put_page(page_id, image)

    worker.put_page = spy  # type: ignore[method-assign]
    run(InProcessPool([worker]), catalog, tmp_path / "events.jsonl")
    assert sorted(sent) == sorted(set(sent)) and len(sent) == 6
    # pages are dropped with the next request: only pages that finished after the worker's
    # last request (here, the last job's) are still held
    assert {str(p).split("-")[0] for p in worker._pages} <= {"j2"}

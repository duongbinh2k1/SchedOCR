from __future__ import annotations

import itertools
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
from schedocr.node.assembly import Assembly, InlineAssembly
from schedocr.node.intake import Arrival
from schedocr.node.loop import Node
from schedocr.node.pool import InProcessPool, WorkerPool
from schedocr.node.render import PageImages
from schedocr.planner.planner import Planner, WorkerSpec
from schedocr.planner.policies import BASELINES, make_policies
from schedocr.worker.worker import Worker
from schedocr.workflow.base import PageDocument, PageOutputs
from schedocr.workflow.ppstructure.workflow import PPStructureV3

PROFILES = ProfileSet("test", 50, [profile(k, "fake", max_batch=4) for k in TaskKind])


def blank(page: Page) -> np.ndarray:
    return np.full((page.height, page.width, 3), 255, dtype=np.uint8)


def make_planner(catalog: Path, workers: list[WorkerId], residency: str = "lru") -> Planner:
    cat = load_catalog(catalog)
    specs = [WorkerSpec(w, 1000) for w in workers]
    policies = make_policies(PROFILES, **{**BASELINES["B2"], "residency": residency})
    return Planner(PPStructureV3(), PROFILES, cat.use, specs, policies)


Done = list[tuple[PageOutputs, PageDocument]]


def run(
    pool: WorkerPool, catalog: Path, log: Path, jobs: int = 3, assembly: Assembly | None = None
) -> Done:
    done: Done = []
    planner = make_planner(catalog, list(pool.workers))
    arrivals = [Arrival(i * 1_000_000, job(f"j{i}", pages=2, size=200)) for i in range(jobs)]
    images = PageImages(blank)
    assembly = assembly or InlineAssembly(fakes.FakeAssembler())
    try:
        with EventLog(log, "test") as events:
            # a clock that advances a fixed step per reading keeps in-process runs deterministic
            ticks = itertools.count(0, 100_000)
            node = Node(
                planner,
                pool,
                images,
                assembly,
                lambda p, d: done.append((p, d)),
                events,
                clock=lambda: next(ticks),
            )
            node.run(arrivals)
    finally:
        images.close()
        assembly.close()
    return done


def test_the_node_runs_jobs_to_completion_and_logs_them(tmp_path: Path) -> None:
    catalog = fakes.fake_catalog(tmp_path / "models.yaml")
    cat = load_catalog(catalog)
    worker = Worker(WorkerId("w0"), fakes.FakeRuntime(), cat.models, PPStructureV3())
    finished = run(InProcessPool([worker]), catalog, tmp_path / "events.jsonl")
    assert sorted(str(p.page.page_id) for p, _ in finished) == [
        f"j{i}-p{k}" for i in range(3) for k in range(2)
    ]
    # layout, det, table, formula, 2 lines, and the recognition assembly asked for
    assert all(len(p.outputs) == 7 for p, _ in finished)
    assert all(d.markdown == "x\nx\nx" for _, d in finished)
    attempts = list(read_events(tmp_path / "events.jsonl", Ev.ASSEMBLY))
    assert sorted(e["attempt"] for e in attempts) == [1] * 6 + [2] * 6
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
    done = run(InProcessPool([worker]), catalog, tmp_path / "events.jsonl")
    assert sorted(sent) == sorted(set(sent)) and len(sent) == 6
    # releases ride on the worker's next request: what it still holds are pages that
    # finished after its last request, never a page in flight, and not every page
    held = set(worker._pages)
    assert held <= {p.page.page_id for p, _ in done} and len(held) < len(sent)

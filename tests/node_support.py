"""A node of fake models (``fakes``), in this process or in worker processes, and jobs run on
it to completion."""

from __future__ import annotations

import itertools
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

import fakes
from helpers import PagesSink, job, profile
from schedocr.config.loader import load_catalog
from schedocr.core.ids import WorkerId
from schedocr.core.jobs import Page
from schedocr.core.kinds import ModelKey, TaskKind
from schedocr.core.profile import ProfileSet
from schedocr.eventlog import EventLog
from schedocr.node.assembly import Assembly, InlineAssembly
from schedocr.node.images import PageImages
from schedocr.node.loop import Node
from schedocr.node.pool import News, ProcessPool, WorkerPool
from schedocr.node.sinks import LogSink, NodeSink
from schedocr.node.sources import Arrival, ScheduledJobs
from schedocr.planner.planner import Planner, WorkerSpec
from schedocr.planner.policies import BASELINES, make_policies
from schedocr.worker.process import WorkerConfig
from schedocr.worker.worker import Worker
from schedocr.workflow.base import PageDocument, PageOutputs
from schedocr.workflow.ppstructure.workflow import PPStructureV3

W0, W1 = WorkerId("w0"), WorkerId("w1")
PROFILES = ProfileSet("test", 50, [profile(k, "fake", max_batch=4) for k in TaskKind])


def blank(page: Page) -> np.ndarray:
    return np.full((page.height, page.width, 3), 255, dtype=np.uint8)


def fake_worker(catalog: Path, worker: WorkerId = W0) -> Worker:
    return Worker(worker, fakes.FakeRuntime(), load_catalog(catalog).models, PPStructureV3())


def fake_planner(
    catalog: Path, workers: Sequence[WorkerId] = (W0,), residency: str = "lru"
) -> Planner:
    specs = [WorkerSpec(w, 1000, PROFILES.context_bytes) for w in workers]
    policies = make_policies(PROFILES, **{**BASELINES["B1"], "residency": residency})
    return Planner(PPStructureV3(), PROFILES, load_catalog(catalog).use, specs, policies)


def a_model(catalog: Path) -> ModelKey:
    return next(iter(load_catalog(catalog).use.values()))


def process_pool(
    catalog: Path, workers: Sequence[WorkerId] = (W0,), batch_timeout_s: float = 60
) -> ProcessPool:
    return ProcessPool(
        [
            WorkerConfig(w, catalog, None, plugins=("fakes",), batch_timeout_s=batch_timeout_s)
            for w in workers
        ]
    )


def next_news(pool: WorkerPool, seconds: float = 60) -> list[News]:
    """What the pool reports next, however long the worker process takes."""
    for _ in range(round(seconds * 10)):
        if news := pool.receive(100):
            return news
    raise AssertionError(f"no news within {seconds} s")


def run(
    pool: WorkerPool,
    catalog: Path,
    log: Path,
    jobs: int = 3,
    workers: Sequence[WorkerId] = (W0,),
    assembly: Assembly | None = None,
    read: Callable[[Page], np.ndarray] = blank,
    sinks: Sequence[NodeSink] = (),
) -> list[tuple[PageOutputs, PageDocument]]:
    """``jobs`` documents of two pages on the workers of ``pool``; the finished pages."""
    sink = PagesSink()
    arrivals = [Arrival(i * 1_000_000, job(f"j{i}", pages=2, size=200)) for i in range(jobs)]
    images = PageImages(read)
    assembly = assembly or InlineAssembly(fakes.FakeAssembler())
    # a clock that advances a fixed step per reading keeps in-process runs deterministic
    ticks = itertools.count(0, 100_000)
    planner = fake_planner(catalog, workers)
    try:
        with EventLog(log, "test") as events:
            node = Node(planner, pool, images, assembly, clock=lambda: next(ticks))
            node.serve(ScheduledJobs(arrivals), [sink, LogSink(events), *sinks])
    finally:
        images.close()
        assembly.close()
    return sink.pages

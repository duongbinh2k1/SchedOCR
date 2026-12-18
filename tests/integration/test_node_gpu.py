"""The node with a Paddle worker process and assembly processes turns real pages into
Markdown end to end (GPU, weights, data)."""

from __future__ import annotations

from pathlib import Path

import pytest

from contract_support import CATALOG, model_dir
from helpers import PagesSink
from schedocr.config.loader import load_catalog, load_profiles
from schedocr.core.events import Ev
from schedocr.core.ids import JobId, PageId, WorkerId
from schedocr.core.jobs import Job, Page
from schedocr.core.units import GIB
from schedocr.eventlog import EventLog, read_events
from schedocr.node.assembly import ProcessAssembly
from schedocr.node.loop import Node
from schedocr.node.pool import ProcessPool
from schedocr.node.render import PageImages, describe, render
from schedocr.node.sinks import LogSink
from schedocr.node.sources import Arrival, ScheduledJobs
from schedocr.planner.planner import Planner, WorkerSpec
from schedocr.planner.policies import BASELINES, make_policies
from schedocr.runtime.budget import BudgetSplit
from schedocr.worker.process import WorkerConfig
from schedocr.workflow.ppstructure.workflow import PPStructureV3

pytestmark = pytest.mark.gpu

PAGES = Path("data/omnidocbench/images")
PROFILE = Path("configs/profiles/rtx5060ti_20261216.yaml")
BUDGET = 4 * GIB
PAGE_COUNT = 5


def test_the_node_turns_real_pages_into_markdown_on_a_4_gib_worker(tmp_path: Path) -> None:
    if not PAGES.is_dir():
        pytest.skip("OmniDocBench images not available")
    infos = [describe(p)[0] for p in sorted(PAGES.iterdir())[:PAGE_COUNT]]
    pages = [
        Page(PageId(f"p{i}"), JobId(f"j{i}"), 0, info.width, info.height)
        for i, info in enumerate(infos)
    ]
    refs = {p.page_id: info.ref for p, info in zip(pages, infos, strict=True)}
    profiles = load_profiles(PROFILE)
    catalog = load_catalog(CATALOG)
    w = WorkerId("w0")
    planner = Planner(
        PPStructureV3(),
        profiles,
        catalog.use,
        [WorkerSpec(w, BUDGET, profiles.context_bytes)],
        make_policies(profiles, **BASELINES["B1"]),
    )
    budget = BudgetSplit(BUDGET, profiles.context_bytes)
    pool = ProcessPool([WorkerConfig(w, CATALOG, budget, model_dir=model_dir().resolve())])
    assembly = ProcessAssembly(catalog.workflow, processes=2)
    images = PageImages(lambda p: render(refs[p.page_id]))
    sink = PagesSink()
    events = tmp_path / "events.jsonl"
    try:
        with EventLog(events, "gpu") as log:
            node = Node(planner, pool, images, assembly, [sink, LogSink(log)])
            node.serve(ScheduledJobs([Arrival(0, Job.arrive(p.job_id, (p,), 0)) for p in pages]))
    finally:
        pool.close()
        assembly.close()
        images.close()

    done = sink.pages
    assert len(done) == PAGE_COUNT
    for page, doc in done:
        assert len(doc.markdown) > 100 and doc.blocks, page.page.page_id
    assert len(list(read_events(events, Ev.JOB_DONE))) == PAGE_COUNT
    assert not list(read_events(events, Ev.OOM, Ev.JOB_FAILED))
    assembled = list(read_events(events, Ev.ASSEMBLY))
    end = max(e["ts_ns"] for e in read_events(events, Ev.RUN_END))
    print(
        f"\n{PAGE_COUNT} pages in {end / 1e9:.1f} s; assembly attempts {len(assembled)}, "
        f"extra tasks {sum(e['more_tasks'] for e in assembled)}, "
        f"assembly time max {max(e['time_ns'] for e in assembled) / 1e6:.0f} ms"
    )
    print(done[0][1].markdown[:400])

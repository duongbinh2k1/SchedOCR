"""The node with a Paddle worker process and assembly processes turns real pages into
Markdown end to end (GPU, weights, data)."""

from __future__ import annotations

from pathlib import Path

import pytest

from contract_support import CATALOG, model_dir
from helpers import PagesSink
from schedocr.core.events import Ev
from schedocr.core.ids import JobId, PageId
from schedocr.core.jobs import Job, Page
from schedocr.core.units import GIB
from schedocr.eventlog import EventLog, read_events
from schedocr.node.build import NodeConfig, start_node
from schedocr.node.render import describe, render
from schedocr.node.sinks import LogSink
from schedocr.node.sources import Arrival, ScheduledJobs
from schedocr.planner.policies import BASELINES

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
    # the product's path: budget split, planner and processes as `serve` builds them
    cfg = NodeConfig(
        catalog=CATALOG,
        profile=PROFILE,
        budget_bytes=BUDGET,
        switches=BASELINES["B1"],
        model_dir=model_dir(),
        assembly_processes=2,
    )
    sink = PagesSink()
    events = tmp_path / "events.jsonl"
    with (
        start_node(cfg, lambda p: render(refs[p.page_id])) as node,
        EventLog(events, "gpu") as log,
    ):
        node.serve(
            ScheduledJobs([Arrival(0, Job.arrive(p.job_id, (p,), 0)) for p in pages]),
            [sink, LogSink(log)],
        )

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

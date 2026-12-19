"""node/output.py: what a run leaves in --out."""

from __future__ import annotations

import json
from pathlib import Path

from schedocr.core.events import Ev, Event
from schedocr.core.ids import JobId, PageId
from schedocr.core.jobs import Page
from schedocr.node.output import DocumentWriter
from schedocr.pages import PageRef
from schedocr.workflow.base import PageDocument, PageOutputs


def page(job: str, index: int) -> PageOutputs:
    return PageOutputs(Page(PageId(f"{job}-p{index}"), JobId(job), index, 10, 10), {}, {})


def test_only_finished_jobs_are_written(tmp_path: Path) -> None:
    refs = {PageId(f"{j}-p{i}"): PageRef(Path(f"{j}{i}.png")) for j in "ab" for i in range(2)}
    with DocumentWriter(tmp_path, refs) as out:
        for job in "ab":
            out.on_page(page(job, 0), PageDocument(f"# {job}", ()))
        out.on_event(Event(Ev.JOB_FAILED, 1, {"job": "b", "reason": "x", "latency_ns": 1}))
        out.on_page(page("a", 1), PageDocument("# a1", ()))
        out.on_event(Event(Ev.JOB_DONE, 2, {"job": "a", "latency_ns": 1, "on_time": True}))
    written = sorted(str(p.relative_to(tmp_path)) for p in (tmp_path / "pages").rglob("*.md"))
    assert written == ["pages/a/a0.md", "pages/a/a1.md"]  # nothing of the failed job
    lines = (tmp_path / "documents.jsonl").read_text().splitlines()
    assert [json.loads(line)["page"] for line in lines] == ["a-p0", "a-p1"]

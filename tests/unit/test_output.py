"""node/output.py: what a run leaves in --out."""

from __future__ import annotations

import json
import re
from pathlib import Path

from schedocr.core.events import Ev, Event
from schedocr.core.ids import JobId, PageId
from schedocr.core.jobs import Page
from schedocr.node.output import DocumentWriter
from schedocr.pages import PageRef
from schedocr.workflow.base import Block, PageDocument, PageOutputs, Role, figure_link


def page(job: str, index: int) -> PageOutputs:
    return PageOutputs(Page(PageId(f"{job}-p{index}"), JobId(job), index, 10, 10), {}, {})


def source(page: Page) -> PageRef:
    return PageRef(Path(f"{page.job_id}{page.index}.png"))


def test_only_finished_jobs_are_written(tmp_path: Path) -> None:
    with DocumentWriter(tmp_path, source) as out:
        for job in "ab":
            out.on_page(page(job, 0), PageDocument(f"# {job}", ()))
        out.on_event(Event(Ev.JOB_FAILED, 1, {"job": "b", "reason": "x", "latency_ns": 1}))
        out.on_page(page("a", 1), PageDocument("# a1", ()))
        out.on_event(Event(Ev.JOB_DONE, 2, {"job": "a", "latency_ns": 1, "on_time": True}))
    written = sorted(str(p.relative_to(tmp_path)) for p in (tmp_path / "pages").rglob("*.md"))
    assert written == ["pages/a/a0.md", "pages/a/a1.md"]  # nothing of the failed job
    lines = (tmp_path / "documents.jsonl").read_text().splitlines()
    assert [json.loads(line)["page"] for line in lines] == ["a-p0", "a-p1"]


def test_figures_are_written_next_to_the_markdown_that_links_them(tmp_path: Path) -> None:
    name = "img_in_image_box_1_2_9_8.jpg"  # both pages have a figure of this name
    with DocumentWriter(tmp_path, source) as out:
        for i, data in enumerate((b"first", b"second")):
            blocks = (
                Block("image", Role.FIGURE, (1, 2, 9, 8), "", name),
                Block("text", Role.TEXT, (0, 0, 1, 1), "x"),
            )
            doc = PageDocument(f'<img src="{figure_link(name)}" />', blocks, {name: data})
            out.on_page(page("a", i), doc)
        out.on_event(Event(Ev.JOB_DONE, 2, {"job": "a", "latency_ns": 1, "on_time": True}))
    records = [json.loads(line) for line in (tmp_path / "documents.jsonl").read_text().splitlines()]
    for i, data in enumerate((b"first", b"second")):
        [linked] = re.findall(r'src="([^"]+)"', (tmp_path / "pages" / "a" / f"a{i}.md").read_text())
        assert (tmp_path / "pages" / "a" / linked).read_bytes() == data
        assert [b["image"] for b in records[i]["blocks"]] == [linked, None]

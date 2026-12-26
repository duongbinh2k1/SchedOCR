"""node/output.py: what a run leaves in --out."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from schedocr.core.events import Ev, Event
from schedocr.core.ids import JobId, PageId
from schedocr.core.jobs import Page
from schedocr.node.output import DocumentWriter
from schedocr.pages import MAX_NAME_BYTES, PageRef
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


def test_every_page_of_a_job_has_a_file_of_its_own_whatever_its_source_is_called(
    tmp_path: Path,
) -> None:
    longest = "a" + "é" * 125 + ".pdf"  # as long as a name can be; cut within an é
    assert len(longest.encode()) == MAX_NAME_BYTES
    sources = [
        PageRef(Path("a.png")),
        PageRef(Path("a~3.png")),  # the name the fourth page would get
        PageRef(Path("a_0.png")),
        PageRef(Path("a.jpg")),
        PageRef(Path("a.pdf"), 0),
        *(PageRef(Path(longest), i) for i in (0, 999)),
        *(PageRef(Path(folder) / longest, 999) for folder in "xy"),
    ]
    with DocumentWriter(tmp_path, lambda p: sources[p.index]) as out:
        for i in range(len(sources)):
            out.on_page(page("a", i), PageDocument(f"page {i}", ()))
        out.on_event(Event(Ev.JOB_DONE, 2, {"job": "a", "latency_ns": 1, "on_time": True}))
    lines = [json.loads(line) for line in (tmp_path / "documents.jsonl").read_text().splitlines()]
    texts = [(tmp_path / "pages" / line["markdown"]).read_text() for line in lines]
    assert texts == [f"page {i}" for i in range(len(sources))]
    names = [Path(line["markdown"]).name for line in lines]
    assert names[:5] == ["a.md", "a~3.md", "a_0.md", "a~3~3.md", "a_0~4.md"]
    assert names[6].startswith("a" + "é" * 100) and names[6].endswith("_999.md")


def test_a_folder_with_documents_is_not_written_to_again(tmp_path: Path) -> None:
    def write(text: str) -> None:
        with DocumentWriter(tmp_path, source) as out:
            out.on_page(page("job-1", 0), PageDocument(text, ()))
            done = {"job": "job-1", "latency_ns": 1, "on_time": True}
            out.on_event(Event(Ev.JOB_DONE, 2, done))

    write("first")
    with pytest.raises(FileExistsError):  # another server would call its first job job-1 too
        write("second")
    [line] = (tmp_path / "documents.jsonl").read_text().splitlines()
    assert (tmp_path / "pages" / json.loads(line)["markdown"]).read_text() == "first"

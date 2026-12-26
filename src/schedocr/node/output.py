"""A node sink writing finished pages: Markdown and figures per page, a JSON line per page."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from types import TracebackType

from schedocr.core.events import Ev, Event
from schedocr.core.jobs import Page
from schedocr.pages import MAX_NAME_BYTES, PageRef
from schedocr.workflow.base import PageDocument, PageOutputs, figure_link

INDEX = "documents.jsonl"


def file_name(stem: str, ending: str = "") -> str:
    """``stem`` and ``ending``; the stem is cut if a file name cannot be that long."""
    room = MAX_NAME_BYTES - len(ending.encode())
    return stem.encode()[:room].decode(errors="ignore") + ending


def markdown_name(ref: PageRef, added: str = "") -> str:
    """The Markdown file of a page, named after its source (scoring tools match on it), with
    ``added`` where another page has that name."""
    number = f"_{ref.index}" if ref.path.suffix.lower() == ".pdf" else ""
    return file_name(ref.path.stem, f"{number}{added}.md")


def relink(markdown: str, page: int, figures: Iterable[str]) -> str:
    """The Markdown of page ``page``, its figures linked as in a document of several pages."""
    for name in figures:
        markdown = markdown.replace(figure_link(name), figure_link(name, page))
    return markdown


@dataclass(frozen=True, slots=True)
class _Held:
    file: str  # within the job
    index: int
    doc: PageDocument
    record: dict[str, object]


class DocumentWriter:
    """``out/pages/<job>/<source>.md``, its figures under ``out/pages/<job>/imgs/<page
    index>/``, and ``out/documents.jsonl`` (every page, with its blocks), written when the
    job is done; a failed job leaves nothing. Pages are named after their source file, within
    their job; a second page of a job with the same name gets ``~<page index>`` added.

    ``out`` must hold no documents yet: job ids start again with every server, so a second one
    would write over the first one's."""

    def __init__(self, out: Path, source: Callable[[Page], PageRef]) -> None:
        self._pages = out / "pages"
        self._source = source
        self._pages.mkdir(parents=True, exist_ok=True)
        self._index = (out / INDEX).open("x", encoding="utf-8")
        self._held: dict[str, list[_Held]] = {}  # per job still running: its pages so far

    def on_event(self, event: Event) -> None:
        if event.ev not in (Ev.JOB_DONE, Ev.JOB_FAILED):
            return
        job = str(event.fields["job"])
        pages = self._held.pop(job, [])
        if event.ev is Ev.JOB_FAILED:
            return
        folder = self._pages / job
        for page in pages:
            folder.mkdir(exist_ok=True)
            markdown = relink(page.doc.markdown, page.index, page.doc.images)
            (folder / page.file).write_text(markdown, encoding="utf-8")
            for name, data in page.doc.images.items():
                figure = folder / figure_link(name, page.index)
                figure.parent.mkdir(parents=True, exist_ok=True)
                figure.write_bytes(data)
            self._index.write(json.dumps(page.record, ensure_ascii=False) + "\n")
        self._index.flush()

    def on_page(self, page: PageOutputs, doc: PageDocument) -> None:
        ref = self._source(page.page)
        job = page.page.job_id
        held = self._held.setdefault(job, [])
        taken = {h.file for h in held}
        added = ""
        while (file := markdown_name(ref, added)) in taken:
            added += f"~{page.page.index}"
        record = {
            "page": page.page.page_id,
            "job": job,
            "source": str(ref.path),
            "index": ref.index,
            "markdown": f"{job}/{file}",
            "blocks": [
                {**asdict(b), "image": b.image and figure_link(b.image, page.page.index)}
                for b in doc.blocks
            ],
        }
        held.append(_Held(file, page.page.index, doc, record))

    def close(self) -> None:
        self._index.close()

    def __enter__(self) -> DocumentWriter:
        return self

    def __exit__(
        self, t: type[BaseException] | None, e: BaseException | None, tb: TracebackType | None
    ) -> None:
        self.close()

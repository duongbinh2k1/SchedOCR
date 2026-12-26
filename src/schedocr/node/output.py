"""A node sink writing finished pages: Markdown and figures per page, a JSON line per page."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from types import TracebackType

from schedocr.core.events import Ev, Event
from schedocr.core.ids import PageId
from schedocr.pages import PageRef
from schedocr.workflow.base import PageDocument, PageOutputs


def markdown_name(ref: PageRef) -> str:
    """The Markdown file of a page, named after its source (scoring tools match on it)."""
    stem = ref.path.stem
    return f"{stem}.md" if ref.path.suffix.lower() != ".pdf" else f"{stem}_{ref.index}.md"


def figure_file(index: int, link: str) -> str:
    """Where a figure of page ``index`` goes, next to the Markdown of the job's pages: two
    pages may each have a figure at the same place, under the same name."""
    return f"imgs/{index}/{Path(link).name}"


def relink(markdown: str, index: int, links: Iterable[str]) -> str:
    """The Markdown of page ``index`` with its figures linked at ``figure_file``."""
    for link in links:
        markdown = markdown.replace(link, figure_file(index, link))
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
    their job; a second page of a job with the same name gets ``~<page index>`` added."""

    def __init__(self, out: Path, refs: Mapping[PageId, PageRef]) -> None:
        self._pages = out / "pages"
        self._refs = refs
        self._pages.mkdir(parents=True, exist_ok=True)
        self._index = (out / "documents.jsonl").open("w", encoding="utf-8")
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
            for link, data in page.doc.images.items():
                figure = folder / figure_file(page.index, link)
                figure.parent.mkdir(parents=True, exist_ok=True)
                figure.write_bytes(data)
            self._index.write(json.dumps(page.record, ensure_ascii=False) + "\n")
        self._index.flush()

    def on_page(self, page: PageOutputs, doc: PageDocument) -> None:
        ref = self._refs[page.page.page_id]
        job = page.page.job_id
        held = self._held.setdefault(job, [])
        file = markdown_name(ref)
        if file in {h.file for h in held}:
            file = f"{Path(file).stem}~{page.page.index}.md"
        record = {
            "page": page.page.page_id,
            "job": job,
            "source": str(ref.path),
            "index": ref.index,
            "markdown": f"{job}/{file}",
            "blocks": [
                {**asdict(b), "image": b.image and figure_file(page.page.index, b.image)}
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

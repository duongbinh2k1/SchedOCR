"""A node sink writing finished pages: Markdown per page and a JSON line per page."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path
from types import TracebackType

from schedocr.core.events import Ev, Event
from schedocr.core.ids import PageId
from schedocr.node.render import PageRef
from schedocr.workflow.base import PageDocument, PageOutputs


def markdown_name(ref: PageRef) -> str:
    """The Markdown file of a page, named after its source (scoring tools match on it)."""
    stem = ref.path.stem
    return f"{stem}.md" if ref.path.suffix.lower() != ".pdf" else f"{stem}_{ref.index}.md"


class DocumentWriter:
    """``out/pages/<job>/<source>.md`` and ``out/documents.jsonl`` (every page, with its
    blocks). Pages are named after their source file, within their job; a second page of a
    job with the same name gets ``~<page index>`` added."""

    def __init__(self, out: Path, refs: Mapping[PageId, PageRef]) -> None:
        self._pages = out / "pages"
        self._refs = refs
        self._pages.mkdir(parents=True, exist_ok=True)
        self._index = (out / "documents.jsonl").open("w", encoding="utf-8")
        self._names: dict[str, set[str]] = {}  # names taken, per job still running

    def on_event(self, event: Event) -> None:
        if event.ev in (Ev.JOB_DONE, Ev.JOB_FAILED):
            self._names.pop(str(event.fields["job"]), None)

    def on_page(self, page: PageOutputs, doc: PageDocument) -> None:
        ref = self._refs[page.page.page_id]
        job = page.page.job_id
        file = markdown_name(ref)
        taken = self._names.setdefault(job, set())
        if file in taken:
            file = f"{Path(file).stem}~{page.page.index}.md"
        taken.add(file)
        name = f"{job}/{file}"
        (self._pages / job).mkdir(exist_ok=True)
        (self._pages / name).write_text(doc.markdown, encoding="utf-8")
        record = {
            "page": page.page.page_id,
            "job": page.page.job_id,
            "source": str(ref.path),
            "index": ref.index,
            "markdown": name,
            "blocks": [asdict(b) for b in doc.blocks],
        }
        self._index.write(json.dumps(record, ensure_ascii=False) + "\n")

    def close(self) -> None:
        self._index.close()

    def __enter__(self) -> DocumentWriter:
        return self

    def __exit__(
        self, t: type[BaseException] | None, e: BaseException | None, tb: TracebackType | None
    ) -> None:
        self.close()

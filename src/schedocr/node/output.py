"""A node sink writing finished pages: Markdown per page and a JSON line per page."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict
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


class DocumentWriter:
    """``out/pages/<job>/<source>.md`` and ``out/documents.jsonl`` (every page, with its
    blocks), written when the job is done; a failed job leaves nothing. Pages are named
    after their source file, within their job; a second page of a job with the same name
    gets ``~<page index>`` added."""

    def __init__(self, out: Path, refs: Mapping[PageId, PageRef]) -> None:
        self._pages = out / "pages"
        self._refs = refs
        self._pages.mkdir(parents=True, exist_ok=True)
        self._index = (out / "documents.jsonl").open("w", encoding="utf-8")
        # per job still running: its pages so far, (file within the job, markdown, record)
        self._held: dict[str, list[tuple[str, str, dict[str, object]]]] = {}

    def on_event(self, event: Event) -> None:
        if event.ev not in (Ev.JOB_DONE, Ev.JOB_FAILED):
            return
        pages = self._held.pop(str(event.fields["job"]), [])
        if event.ev is Ev.JOB_FAILED:
            return
        for file, markdown, record in pages:
            (self._pages / str(record["job"])).mkdir(exist_ok=True)
            (self._pages / str(record["job"]) / file).write_text(markdown, encoding="utf-8")
            self._index.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._index.flush()

    def on_page(self, page: PageOutputs, doc: PageDocument) -> None:
        ref = self._refs[page.page.page_id]
        job = page.page.job_id
        held = self._held.setdefault(job, [])
        file = markdown_name(ref)
        if file in {f for f, _, _ in held}:
            file = f"{Path(file).stem}~{page.page.index}.md"
        record = {
            "page": page.page.page_id,
            "job": job,
            "source": str(ref.path),
            "index": ref.index,
            "markdown": f"{job}/{file}",
            "blocks": [asdict(b) for b in doc.blocks],
        }
        held.append((file, doc.markdown, record))

    def close(self) -> None:
        self._index.close()

    def __enter__(self) -> DocumentWriter:
        return self

    def __exit__(
        self, t: type[BaseException] | None, e: BaseException | None, tb: TracebackType | None
    ) -> None:
        self.close()

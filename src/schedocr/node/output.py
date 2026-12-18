"""A node sink writing finished pages: Markdown per page and a JSON line per page."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path
from types import TracebackType

from schedocr.core.events import Event
from schedocr.core.ids import PageId
from schedocr.node.render import PageRef
from schedocr.workflow.base import PageDocument, PageOutputs


def markdown_name(ref: PageRef) -> str:
    """The Markdown file of a page, named after its source (scoring tools match on it)."""
    stem = ref.path.stem
    return f"{stem}.md" if ref.path.suffix.lower() != ".pdf" else f"{stem}_{ref.index}.md"


class DocumentWriter:
    """``out/pages/<job>/<source>.md`` and ``out/documents.jsonl`` (every page, with its
    blocks). Pages are named after their source file, within their job."""

    def __init__(self, out: Path, refs: Mapping[PageId, PageRef]) -> None:
        self._pages = out / "pages"
        self._refs = refs
        self._pages.mkdir(parents=True, exist_ok=True)
        self._index = (out / "documents.jsonl").open("w", encoding="utf-8")

    def on_event(self, event: Event) -> None:
        pass

    def on_page(self, page: PageOutputs, doc: PageDocument) -> None:
        ref = self._refs[page.page.page_id]
        name = f"{page.page.job_id}/{markdown_name(ref)}"
        (self._pages / page.page.job_id).mkdir(exist_ok=True)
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

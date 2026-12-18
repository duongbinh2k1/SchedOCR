"""Builders for tests."""

from __future__ import annotations

from schedocr.config.loader import NO_RESIZE
from schedocr.core.events import Event
from schedocr.core.ids import JobId, PageId
from schedocr.core.jobs import Job, Page
from schedocr.core.kinds import ModelKey, TaskKind
from schedocr.core.profile import ModelProfile
from schedocr.core.spec import AdapterSpec, InputResize
from schedocr.workflow.base import PageDocument, PageOutputs


def job(job_id: str = "j1", pages: int = 1, arrival_ns: int = 0, size: int = 1000) -> Job:
    jid = JobId(job_id)
    return Job.arrive(
        jid,
        tuple(Page(PageId(f"{job_id}-p{i}"), jid, i, size, size) for i in range(pages)),
        arrival_ns,
    )


def profile(
    kind: TaskKind = TaskKind.TEXT_REC,
    name: str = "m",
    *,
    max_batch: int = 8,
    autoregressive: bool = False,
    resize: InputResize = NO_RESIZE,
) -> ModelProfile:
    return ModelProfile(
        model=ModelKey(kind, name),
        spec=AdapterSpec(max_batch, resize, autoregressive),
        weights_bytes=100,
        load_ns=1000,
        evict_ns=10,
        act_base_bytes=10,
        act_per_item_bytes=2.0,
        act_per_px_bytes=0.5,
        run_base_ns=100,
        run_per_item_ns=10.0,
        run_per_px_ns=1.0,
        run_per_out_ns=5.0,
    )


class PagesSink:
    """A node sink keeping finished pages."""

    def __init__(self) -> None:
        self.pages: list[tuple[PageOutputs, PageDocument]] = []

    def on_event(self, event: Event) -> None:
        pass

    def on_page(self, page: PageOutputs, doc: PageDocument) -> None:
        self.pages.append((page, doc))

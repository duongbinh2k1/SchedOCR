"""The server without its node: the test plays the node."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image as PILImage
from starlette.testclient import TestClient
from starlette.types import ASGIApp

from helpers import job
from schedocr.core.events import Ev, Event
from schedocr.core.ids import JobId, PageId
from schedocr.core.jobs import Page, Slo
from schedocr.core.units import NS_PER_S
from schedocr.pages import PageRef, view
from schedocr.server.app import make_app
from schedocr.server.intake import Intake
from schedocr.server.jobs import JobStore, QueuedJobs
from schedocr.server.spool import Spool
from schedocr.workflow.base import Block, PageDocument, PageOutputs, Role, figure_link

FIGURE = "img_in_image_box_1_2_9_8.jpg"


def png(width: int = 30, height: int = 20) -> bytes:
    buf = io.BytesIO()
    PILImage.fromarray(np.full((height, width, 3), 255, np.uint8)).save(buf, format="PNG")
    return buf.getvalue()


async def draw(ref: PageRef, max_px: int) -> bytes:
    return view(ref, max_px)


class Server:
    def __init__(self, tmp_path: Path, keep_bytes: int = 1 << 20, keep_ended: int = 100) -> None:
        self.now = 7 * NS_PER_S
        self.queue = QueuedJobs()
        self.spool = Spool(tmp_path / "spool", keep_bytes)
        self.store = JobStore(keep_ended, on_drop=self.spool.drop)
        self.intake = Intake(self.spool, self.queue, self.store, Slo())
        self.http = TestClient(self.app())

    def app(self, **options: Any) -> ASGIApp:
        return make_app(
            self.intake, self.store, self.spool, draw, lambda: self.now, lambda: True, {"gpu": "x"},
            **options,
        )  # fmt: skip

    def post(self, *names: str, job: str | None = None) -> Any:
        files = [("file", (n, png(), "image/png")) for n in names]
        return self.http.post("/jobs", params={} if job is None else {"id": job}, files=files)

    def event(self, ev: Ev, **fields: object) -> None:
        for sink in (self.spool, self.store):  # the order of server/run.py
            sink.on_event(Event(ev, self.now, fields))

    def done(self, job: str, *docs: PageDocument) -> None:
        """The job runs and is done, with a document per page."""
        self.event(Ev.JOB_ARRIVED, job=job)
        for i, doc in enumerate(docs):
            page = Page(PageId(f"{job}-p{i}"), JobId(job), i, 30, 20)
            for sink in (self.spool, self.store):
                sink.on_page(PageOutputs(page, {}, {}), doc)
        self.event(Ev.JOB_DONE, job=job, latency_ns=1, on_time=True)


def with_figure(text: str, data: bytes) -> PageDocument:
    block = Block("image", Role.FIGURE, (1, 2, 9, 8), "", FIGURE)
    return PageDocument(f'{text} <img src="{figure_link(FIGURE)}" />', (block,), {FIGURE: data})


def ended(store: JobStore, job_id: str, failed: bool = False) -> None:
    """A job of one page is accepted, and has ended."""
    store.add(job(job_id))
    fields = {"job": job_id, "latency_ns": 1, "on_time": True, "reason": "x"}
    store.on_event(Event(Ev.JOB_FAILED if failed else Ev.JOB_DONE, 0, fields))

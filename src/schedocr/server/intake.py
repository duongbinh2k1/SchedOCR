"""Accepting a job: its files go to a spool directory, their pages are measured from the file
headers, and the job is stamped with the arrival time the request was received at and the
deadline the SLO gives it."""

from __future__ import annotations

import re
import shutil
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from schedocr.core.events import Ev, Event
from schedocr.core.ids import JobId, PageId
from schedocr.core.jobs import DEFAULT_SLO, Job, Page, Slo
from schedocr.node.render import IMAGE_SUFFIXES, PageRef, describe
from schedocr.server.jobs import JobStore, QueuedJobs
from schedocr.workflow.base import PageDocument, PageOutputs

JOB_ID = re.compile(r"[A-Za-z0-9_.-]{1,64}")


class RejectedError(ValueError):
    """A request that cannot become a job; ``status`` is the HTTP status to answer with."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status


@dataclass(frozen=True, slots=True)
class Upload:
    name: str  # the client's file name
    data: bytes


class Intake:
    def __init__(
        self,
        spool: Path,
        refs: dict[PageId, PageRef],
        queue: QueuedJobs,
        store: JobStore,
        slo: Slo = DEFAULT_SLO,
    ) -> None:
        self._spool = spool
        self._refs = refs  # read by the node's page reader and document writer
        self._queue = queue
        self._store = store
        self._slo = slo
        self._lock = threading.Lock()
        self._next = 0

    def accept(self, uploads: Sequence[Upload], job_id: str | None, arrival_ns: int) -> Job:
        """A job of the uploaded files' pages, in order, arrived at ``arrival_ns``."""
        if not uploads:
            raise RejectedError(400, "a job needs at least one file")
        job_id = self._job_id(job_id)
        folder = self._spool / job_id
        try:
            pages, refs = self._pages(JobId(job_id), uploads, folder)
            job = Job.arrive(JobId(job_id), tuple(pages), arrival_ns, self._slo)
            if not self._store.add(job):
                raise RejectedError(409, f"job {job_id} exists")
        except BaseException:
            shutil.rmtree(folder, ignore_errors=True)
            raise
        self._refs.update(refs)
        self._queue.put(job)
        return job

    # --- node sink: a job that ended leaves the spool -----------------------------------

    def on_event(self, event: Event) -> None:
        if event.ev in (Ev.JOB_DONE, Ev.JOB_FAILED):
            self._ended(str(event.fields["job"]))

    def on_page(self, page: PageOutputs, doc: PageDocument) -> None:
        pass

    def _ended(self, job_id: str) -> None:
        prefix = f"{job_id}-p"
        for page_id in [p for p in self._refs if p.startswith(prefix)]:
            del self._refs[page_id]
        shutil.rmtree(self._spool / job_id, ignore_errors=True)

    def _job_id(self, wanted: str | None) -> str:
        if wanted is not None:
            if not JOB_ID.fullmatch(wanted):
                raise RejectedError(400, f"a job id is 1-64 of A-Z a-z 0-9 _ . - : {wanted!r}")
            if self._store.taken(wanted):
                raise RejectedError(409, f"job {wanted} exists")
            return wanted
        with self._lock:
            while True:
                self._next += 1
                job_id = f"job-{self._next}"
                if not self._store.taken(job_id):
                    return job_id

    def _pages(
        self, job_id: JobId, uploads: Sequence[Upload], folder: Path
    ) -> tuple[list[Page], dict[PageId, PageRef]]:
        pages: list[Page] = []
        refs: dict[PageId, PageRef] = {}
        for n, upload in enumerate(uploads):
            name = Path(upload.name).name  # no directories from the client
            if Path(name).suffix.lower() not in {".pdf", *IMAGE_SUFFIXES}:
                raise RejectedError(415, f"{name}: not a PDF or an image")
            # one folder per file keeps the client's name (documents are named after it)
            path = folder / str(n) / name
            path.parent.mkdir(parents=True)
            path.write_bytes(upload.data)
            try:
                infos = describe(path)
            except Exception as e:
                raise RejectedError(400, f"{name}: unreadable ({e})") from e
            for info in infos:
                page = Page(PageId(f"{job_id}-p{len(pages)}"), job_id, len(pages),
                            info.width, info.height)  # fmt: skip
                pages.append(page)
                refs[page.page_id] = info.ref
        if not pages:
            raise RejectedError(400, "the files hold no page")
        return pages, refs

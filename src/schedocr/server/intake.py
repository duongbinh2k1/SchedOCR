"""Accepting a job: its files go to a spool folder of their own, their pages are measured
from the file headers, and the job is stamped with the arrival time its request came in at
and the deadline the SLO gives it. When the job ends (a node sink event), its folder and
page references go.

Spool folders are named by an internal serial number, never by the client's job id.
"""

from __future__ import annotations

import re
import shutil
import threading
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import BinaryIO

from schedocr.core.events import Ev, Event
from schedocr.core.ids import JobId, PageId
from schedocr.core.jobs import DEFAULT_SLO, Job, Page, Slo
from schedocr.node.render import IMAGE_SUFFIXES, PageRef, describe
from schedocr.server.jobs import JobStore, QueuedJobs
from schedocr.workflow.base import PageDocument, PageOutputs

# A letter or digit first: no ".", "..", or hidden names.
JOB_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")
SUFFIXES = frozenset({".pdf", *IMAGE_SUFFIXES})
MAX_NAME_BYTES = 255  # the file system's limit (names are kept in the spool)
MAX_PAGES = 1000  # per job
# A page is decoded whole in memory (3 bytes a pixel). OmniDocBench's largest page is 145 M
# pixels (a 10142 x 14342 scan); an A4 PDF page at the rendering dpi is about 4 M.
MAX_PAGE_PIXELS = 200_000_000


class RejectedError(ValueError):
    """A request that cannot become a job; ``status`` is the HTTP status to answer with."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status


@dataclass(frozen=True, slots=True)
class Upload:
    name: str  # the client's file name
    file: BinaryIO


@dataclass(slots=True)
class _Spooled:
    folder: Path
    pages: list[PageId] = field(default_factory=list)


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
        self._refs = refs  # read (by key) by the node's page reader and document writer
        self._queue = queue
        self._store = store
        self._slo = slo
        self._lock = threading.Lock()
        self._serial = 0
        self._auto = 0
        self._spooled: dict[str, _Spooled] = {}  # jobs whose files are on disk

    def check_id(self, wanted: str | None) -> None:
        """Refuse a bad or taken job id (before the request body is read)."""
        if wanted is None:
            return
        if not JOB_ID.fullmatch(wanted):
            raise RejectedError(
                400, f"a job id is 1-64 of A-Z a-z 0-9 _ . -, from a letter or digit: {wanted!r}"
            )
        if self._store.taken(wanted):
            raise RejectedError(409, f"job {wanted} exists")

    def accept(self, uploads: Sequence[Upload], wanted: str | None, arrival_ns: int) -> Job:
        """A job of the uploaded files' pages, in order, arrived at ``arrival_ns``."""
        self.check_id(wanted)
        if not uploads:
            raise RejectedError(400, "a job needs at least one file")
        with self._lock:
            job_id = wanted if wanted is not None else self._new_id()
            if job_id in self._spooled:  # being accepted, or an ended job not cleared yet
                raise RejectedError(409, f"job {job_id} exists")
            self._serial += 1
            spooled = _Spooled(self._spool / f"{self._serial:08d}")
            self._spooled[job_id] = spooled
        added = False
        try:
            pages, refs = self._pages(JobId(job_id), uploads, spooled.folder)
            job = Job.arrive(JobId(job_id), tuple(pages), arrival_ns, self._slo)
            spooled.pages = list(refs)
            self._refs.update(refs)
            if not self._store.add(job):
                raise RejectedError(409, f"job {job_id} exists")
            added = True
            self._queue.put(job)
        except BaseException:
            if added:
                self._store.discard(job_id)
            self._clear(job_id)
            raise
        return job

    # --- node sink: a job that ended leaves the spool --------------------------------------

    def on_event(self, event: Event) -> None:
        if event.ev in (Ev.JOB_DONE, Ev.JOB_FAILED):
            self._clear(str(event.fields["job"]))

    def on_page(self, page: PageOutputs, doc: PageDocument) -> None:
        pass

    # ----------------------------------------------------------------------------------------

    def _clear(self, job_id: str) -> None:
        with self._lock:
            spooled = self._spooled.pop(job_id, None)
        if spooled is None:
            return
        for page_id in spooled.pages:
            self._refs.pop(page_id, None)
        shutil.rmtree(spooled.folder, ignore_errors=True)

    def _new_id(self) -> str:
        while True:
            self._auto += 1
            job_id = f"job-{self._auto}"
            if not self._store.taken(job_id) and job_id not in self._spooled:
                return job_id

    def _pages(
        self, job_id: JobId, uploads: Sequence[Upload], folder: Path
    ) -> tuple[list[Page], dict[PageId, PageRef]]:
        pages: list[Page] = []
        refs: dict[PageId, PageRef] = {}
        for n, upload in enumerate(uploads):
            name = Path(upload.name).name  # no directories from the client
            if not name or Path(name).suffix.lower() not in SUFFIXES:
                raise RejectedError(415, f"{name!r}: not a PDF or an image")
            if len(name.encode()) > MAX_NAME_BYTES:
                raise RejectedError(400, f"a file name is at most {MAX_NAME_BYTES} bytes")
            # a folder per file keeps the client's name (documents are named after it)
            path = folder / str(n) / name
            path.parent.mkdir(parents=True)
            with path.open("wb") as out:
                shutil.copyfileobj(upload.file, out)
            try:
                infos = describe(path)
            except Exception as e:
                raise RejectedError(400, f"{name}: unreadable ({e})") from e
            for info in infos:
                if info.width * info.height > MAX_PAGE_PIXELS:
                    raise RejectedError(
                        413, f"{name}: a page of {info.width}x{info.height} px is too large"
                    )
                index = len(pages)
                if index >= MAX_PAGES:
                    raise RejectedError(413, f"a job is at most {MAX_PAGES} pages")
                page = Page(PageId(f"{job_id}-p{index}"), job_id, index, info.width, info.height)
                pages.append(page)
                refs[page.page_id] = info.ref
        if not pages:
            raise RejectedError(400, "the files hold no page")
        return pages, refs

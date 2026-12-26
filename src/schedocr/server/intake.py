"""Accepting a job: its files go to a folder of their own (``Spool``), their pages are
measured from the file headers, and the job is stamped with the arrival time its request came
in at and the deadline the SLO gives it.
"""

from __future__ import annotations

import re
import shutil
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

from schedocr.core.ids import JobId, PageId
from schedocr.core.jobs import DEFAULT_SLO, Job, Page, Slo
from schedocr.pages import IMAGE_SUFFIXES, PageRef, describe
from schedocr.server.jobs import JobStore, QueuedJobs
from schedocr.server.spool import Spool

# A letter or digit first: no ".", "..", or hidden names.
JOB_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")
SUFFIXES = frozenset({".pdf", *IMAGE_SUFFIXES})
MAX_NAME_BYTES = 255  # the file system's limit (names are kept in the spool)
MAX_PAGES = 1000  # per job
# A page is decoded whole in memory (3 bytes a pixel). OmniDocBench's largest page is 145 M
# pixels (a 10142 x 14342 scan); an A4 PDF page at the rendering dpi is about 2 M.
MAX_PAGE_PIXELS = 200_000_000
# A job's pages may all be in memory at once, in the node and again in each worker: under
# earliest deadline first a job's pages all go through one model before the next is loaded
# (03-design §3.4). So this is about 500 A4 pages, and 3 GB of host memory in the node and in
# each worker. It is per job: large jobs with close deadlines add up.
MAX_JOB_PIXELS = 1_000_000_000


class RejectedError(ValueError):
    """A request that cannot become a job; ``status`` is the HTTP status to answer with."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status


@dataclass(frozen=True, slots=True)
class Upload:
    name: str  # the client's file name
    file: BinaryIO


class Intake:
    def __init__(
        self,
        spool: Spool,
        queue: QueuedJobs,
        store: JobStore,
        slo: Slo = DEFAULT_SLO,
    ) -> None:
        self._spool = spool
        self._queue = queue
        self._store = store
        self._slo = slo
        self._lock = threading.Lock()
        self._auto = 0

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
            folder = self._spool.open(job_id)
        if folder is None:  # being accepted by another request
            raise RejectedError(409, f"job {job_id} exists")
        added = False
        try:
            pages, refs = self._pages(JobId(job_id), uploads, folder)
            job = Job.arrive(JobId(job_id), tuple(pages), arrival_ns, self._slo)
            self._spool.add_pages(job_id, refs)
            if not self._store.add(job, [Path(u.name).name for u in uploads]):
                raise RejectedError(409, f"job {job_id} exists")
            added = True
            self._queue.put(job)
        except BaseException:
            if added:
                self._store.discard(job_id)
            self._spool.drop(job_id)
            raise
        return job

    def _new_id(self) -> str:
        while True:
            self._auto += 1
            job_id = f"job-{self._auto}"
            if not self._store.taken(job_id) and not self._spool.has(job_id):
                return job_id

    def _pages(
        self, job_id: JobId, uploads: Sequence[Upload], folder: Path
    ) -> tuple[list[Page], dict[PageId, PageRef]]:
        pages: list[Page] = []
        refs: dict[PageId, PageRef] = {}
        pixels = 0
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
                reason = str(e).replace(str(path), name)  # not where the server keeps it
                raise RejectedError(400, f"{name}: unreadable ({reason})") from e
            for info in infos:
                if info.width * info.height > MAX_PAGE_PIXELS:
                    raise RejectedError(
                        413, f"{name}: a page of {info.width}x{info.height} px is too large"
                    )
                index = len(pages)
                if index >= MAX_PAGES:
                    raise RejectedError(413, f"a job is at most {MAX_PAGES} pages")
                pixels += info.width * info.height
                if pixels > MAX_JOB_PIXELS:
                    raise RejectedError(
                        413,
                        f"a job is at most {MAX_JOB_PIXELS // 10**6} megapixels, all pages "
                        f"together (page {index + 1} is past it): split it, and send each part "
                        "once the one before is done",
                    )
                page = Page(PageId(f"{job_id}-p{index}"), job_id, index, info.width, info.height)
                pages.append(page)
                refs[page.page_id] = info.ref
        if not pages:
            raise RejectedError(400, "the files hold no page")
        return pages, refs

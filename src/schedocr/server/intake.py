"""Accepting a job: its files go to a folder of their own (``Spool``), their pages are
measured from the file headers, and the job is stamped with the arrival time its request came
in at and the deadline the SLO gives it.

A job id names one job for as long as the server runs, also after the job is forgotten. So
whoever still hears of a job that is gone (a client, the node, a cache) never takes another
for it.
"""

from __future__ import annotations

import itertools
import re
import shutil
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

from schedocr.core.ids import JobId, PageId
from schedocr.core.jobs import DEFAULT_SLO, Job, Page, Slo
from schedocr.pages import IMAGE_SUFFIXES, MAX_NAME_BYTES, PageInfo, PageRef, describe
from schedocr.server.jobs import JobStore, QueuedJobs
from schedocr.server.spool import Spool

# A letter or digit first: no ".", "..", or hidden names.
JOB_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")
SUFFIXES = frozenset({".pdf", *IMAGE_SUFFIXES})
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


def _used(job_id: str) -> RejectedError:
    return RejectedError(409, f"job id {job_id} was used before")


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
        describe: Callable[[Path], list[PageInfo]] = describe,
    ) -> None:
        self._spool = spool
        self._queue = queue
        self._store = store
        self._slo = slo
        self._describe = describe
        self._lock = threading.Lock()  # of the ids
        self._ids: set[str] = set()  # of every job there was, and those being accepted
        self._numbers = itertools.count(1)

    def check_id(self, wanted: str | None) -> None:
        """Refuse a bad job id, or a used one (before the request body is read)."""
        if wanted is None:
            return
        if not JOB_ID.fullmatch(wanted):
            raise RejectedError(
                400, f"a job id is 1-64 of A-Z a-z 0-9 _ . -, from a letter or digit: {wanted!r}"
            )
        with self._lock:
            if wanted in self._ids:
                raise _used(wanted)

    def accept(self, uploads: Sequence[Upload], wanted: str | None, arrival_ns: int) -> Job:
        """A job of the uploaded files' pages, in order, arrived at ``arrival_ns``."""
        self.check_id(wanted)
        if not uploads:
            raise RejectedError(400, "a job needs at least one file")
        job_id = self._take_id(wanted)
        try:
            pages, refs = self._pages(job_id, uploads, self._spool.open(job_id))
            job = Job.arrive(job_id, tuple(pages), arrival_ns, self._slo)
            self._spool.add_pages(job_id, refs)
            self._store.add(job, [Path(u.name).name for u in uploads])
            self._queue.put(job)
        except BaseException:  # there was no such job: its id is free again
            self._store.discard(job_id)
            self._spool.drop(job_id)
            with self._lock:
                self._ids.discard(job_id)
            raise
        return job

    def _take_id(self, wanted: str | None) -> JobId:
        with self._lock:
            if wanted is None:
                names = (f"job-{n}" for n in self._numbers)
                job_id = next(name for name in names if name not in self._ids)
            elif wanted in self._ids:  # by a request since check_id
                raise _used(wanted)
            else:
                job_id = wanted
            self._ids.add(job_id)
            return JobId(job_id)

    def _pages(
        self, job_id: JobId, uploads: Sequence[Upload], folder: Path
    ) -> tuple[list[Page], list[PageRef]]:
        pages: list[Page] = []
        refs: list[PageRef] = []
        pixels = 0
        for n, upload in enumerate(uploads):
            name = Path(upload.name).name  # no directories from the client
            if not name or Path(name).suffix.lower() not in SUFFIXES:
                raise RejectedError(415, f"{name!r}: not a PDF or an image")
            if "\0" in name or len(name.encode()) > MAX_NAME_BYTES:  # the spool keeps the name
                raise RejectedError(
                    400, f"a file name is at most {MAX_NAME_BYTES} bytes, none of them zero"
                )
            # a folder per file keeps the client's name (documents are named after it)
            path = folder / str(n) / name
            path.parent.mkdir(parents=True)
            with path.open("wb") as out:
                shutil.copyfileobj(upload.file, out)
            try:
                infos = self._describe(path)
            except Exception as e:
                # not where the server keeps it (the folder only: an error may show the name
                # in quotes, with its odd characters escaped), nor its name twice
                reason = str(e).replace(f"{path.parent}/", "").removeprefix(f"{name}: ")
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
                refs.append(info.ref)
        if not pages:
            raise RejectedError(400, "the files hold no page")
        return pages, refs

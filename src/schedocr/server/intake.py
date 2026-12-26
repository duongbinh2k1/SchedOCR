"""Accepting a job: store its files (``Spool``), read the page sizes, set arrival and deadline.

A job id is never used again while the server runs, even after the job is forgotten, so a late
reference to it cannot reach another job.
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

# a letter or digit first: no ".", ".." or hidden names
JOB_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")
SUFFIXES = frozenset({".pdf", *IMAGE_SUFFIXES})
MAX_PAGES = 1000  # per job
# at 3 bytes a pixel in memory; OmniDocBench's largest page has 145 M, an A4 PDF page about 2 M
MAX_PAGE_PIXELS = 200_000_000
# All pages of a job can be in memory at once (03-design §3.4): 3 GB in the node and in each
# worker, or about 500 A4 pages. Large jobs with close deadlines add up.
MAX_JOB_PIXELS = 1_000_000_000


class RejectedError(ValueError):
    """A request that cannot become a job; ``status`` is the HTTP status."""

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
        self._lock = threading.Lock()  # guards _ids
        self._ids: set[str] = set()  # every id used so far, or being accepted
        self._numbers = itertools.count(1)

    def check_id(self, wanted: str | None) -> None:
        """Refuse a bad or used job id; called before the request body is read."""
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
        except BaseException:  # not accepted: free the id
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
            elif wanted in self._ids:  # taken since check_id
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
            # one folder per file, as documents are named after the client's file name
            path = folder / str(n) / name
            path.parent.mkdir(parents=True)
            with path.open("wb") as out:
                shutil.copyfileobj(upload.file, out)
            try:
                infos = self._describe(path)
            except Exception as e:
                # without the server's folder (the name after it may be escaped) or a leading name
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

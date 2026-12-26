"""The files of the jobs the server holds: what was uploaded, and the figures cut from the
pages. A running job's are needed to read its pages; a done job's stay so that its pages can
be looked at, until the job is dropped (``JobStore``) or the files of done jobs take more than
``keep_bytes`` (the oldest go first). A failed job's go at once.

Each job has a folder, named by an internal serial number, never by the client's job id.
Used by the HTTP threads and the node's, behind a lock.
"""

from __future__ import annotations

import logging
import secrets
import shutil
import threading
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

from schedocr.core.events import Ev, Event
from schedocr.core.jobs import Page
from schedocr.pages import PageRef
from schedocr.workflow.base import PageDocument, PageOutputs

log = logging.getLogger(__name__)

KEEP_BYTES = 2 << 30


@dataclass(slots=True)
class _Folder:
    path: Path
    pages: list[PageRef] = field(default_factory=list)
    size: int = 0
    done: bool = False


class Spool:
    def __init__(self, root: Path, keep_bytes: int = KEEP_BYTES) -> None:
        self._root = root
        self._keep_bytes = keep_bytes
        self._lock = threading.Lock()
        self._serial = 0
        self._folders: dict[str, _Folder] = {}  # done ones in the order they were done
        self._kept = 0  # bytes of the done ones
        # tells this server's folders from those of one before it (``tag``)
        self._token = secrets.token_hex(4)

    def open(self, job_id: str) -> Path:
        """A folder for a new job's files."""
        with self._lock:
            self._serial += 1
            folder = _Folder(self._root / f"{self._serial:08d}")
            self._folders[job_id] = folder
            return folder.path

    def add_pages(self, job_id: str, pages: list[PageRef]) -> None:
        """The job's pages, in order, once its files are written."""
        size = _size({ref.path for ref in pages})
        with self._lock:
            folder = self._folders[job_id]
            folder.pages = pages
            folder.size += size

    def drop(self, job_id: str) -> None:
        """Delete the job's files, if it has any."""
        with self._lock:
            self._drop(job_id)

    # --- for the node: a running job's files are there -------------------------------------

    def source(self, page: Page) -> PageRef:
        with self._lock:
            return self._folders[page.job_id].pages[page.index]

    # --- for whoever looks at a job --------------------------------------------------------

    def page(self, job_id: str, index: int) -> PageRef | None:
        with self._lock:
            folder = self._folders.get(job_id)
            return folder.pages[index] if folder and index < len(folder.pages) else None

    def figures(self, job_id: str, index: int) -> dict[str, Path]:
        """The files of the figures of a page, by name."""
        with self._lock:
            folder = self._folders.get(job_id)
        if folder is None:
            return {}
        try:
            return {p.name: p for p in sorted(_figures(folder.path, index).iterdir())}
        except OSError:  # it has none, or they were dropped meanwhile
            return {}

    def tag(self, job_id: str) -> str | None:
        """Names the job's files, for caches: a job of another server has another, whatever
        its id."""
        with self._lock:
            folder = self._folders.get(job_id)
            return None if folder is None else f"{self._token}-{folder.path.name}"

    # --- node sink --------------------------------------------------------------------------

    def on_page(self, page: PageOutputs, doc: PageDocument) -> None:
        job_id = page.page.job_id
        with self._lock:
            folder = self._folders.get(job_id)
        if folder is None or not doc.images or not self._keep_bytes:
            return
        figures = _figures(folder.path, page.page.index)
        try:
            figures.mkdir(parents=True, exist_ok=True)
            for name, data in doc.images.items():
                (figures / name).write_bytes(data)
        except OSError as e:  # only the view of the job lacks them; the node goes on
            log.warning("figures of %s not kept: %s", page.page.page_id, e)
            return
        with self._lock:
            folder.size += sum(map(len, doc.images.values()))

    def on_event(self, event: Event) -> None:
        if event.ev is Ev.JOB_FAILED:
            self.drop(str(event.fields["job"]))
        elif event.ev is Ev.JOB_DONE:
            self._done(str(event.fields["job"]))

    # -----------------------------------------------------------------------------------------

    def _done(self, job_id: str) -> None:
        with self._lock:
            folder = self._folders.pop(job_id, None)
            if folder is None:
                return
            self._folders[job_id] = folder  # now the last of the done ones
            folder.done = True
            self._kept += folder.size
            while self._kept > self._keep_bytes:
                self._drop(next(j for j, f in self._folders.items() if f.done))

    def _drop(self, job_id: str) -> None:
        folder = self._folders.pop(job_id, None)
        if folder is None:
            return
        if folder.done:
            self._kept -= folder.size
        shutil.rmtree(folder.path, ignore_errors=True)


def _figures(folder: Path, index: int) -> Path:
    return folder / "figures" / str(index)


def _size(files: Iterable[Path]) -> int:
    return sum(f.stat().st_size for f in files)

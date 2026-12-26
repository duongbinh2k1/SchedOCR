"""Page images for the node: decoded and read ahead off the loop.

``read`` (``pages.PageReader.render``) is called in a few threads: pages are read ahead in
arrival order, at most ``READ_AHEAD`` of them not yet asked for, and a page a worker needs that
is not decoding yet is decoded in threads of its own, not queued behind the read-ahead; the loop
waits only if it is not decoded yet, and at most ``timeouts.PAGE_READ_S``. Images are released
when their page is done, so memory follows the pages in flight, not the backlog; but under
earliest deadline first those can be all the pages of a job, or of several with close deadlines
(03-design §3.4), which is why the server's intake limits a job's pixels.
"""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import Future

from schedocr import timeouts
from schedocr.core.contracts import Image
from schedocr.core.ids import PageId
from schedocr.core.jobs import Page
from schedocr.threads import DaemonThreads

READ_THREADS = 4
READ_AHEAD = 16  # pages decoded before a worker needs them


class PageImages:
    """Page images of the pages in flight, decoded ahead in threads."""

    def __init__(
        self,
        read: Callable[[Page], Image],
        threads: int = READ_THREADS,
        read_ahead: int = READ_AHEAD,
    ) -> None:
        self._read = read
        self._threads = DaemonThreads("schedocr-read-ahead", threads)
        # pages needed now: not behind the read-ahead
        self._now = DaemonThreads("schedocr-read-now", threads)
        self._read_ahead = read_ahead
        self._images: dict[PageId, Future[Image]] = {}
        self._ahead: set[PageId] = set()  # decoded (or decoding) but not asked for yet
        self._waiting: dict[PageId, Page] = {}  # to read ahead, in arrival order

    def prefetch(self, page: Page) -> None:
        if page.page_id not in self._images and page.page_id not in self._waiting:
            self._waiting[page.page_id] = page
            self._fill()

    def get(self, page: Page) -> Image:
        future = self._images.get(page.page_id)
        if future is None or future.cancel():  # not started yet: decode it now
            self._waiting.pop(page.page_id, None)
            self._images[page.page_id] = self._now.submit(self._checked, page)
        self._ahead.discard(page.page_id)
        self._fill()
        return self._images[page.page_id].result(timeout=timeouts.PAGE_READ_S)

    def release(self, page_id: PageId) -> None:
        self._waiting.pop(page_id, None)
        self._ahead.discard(page_id)
        future = self._images.pop(page_id, None)
        if future is not None:
            future.cancel()
        self._fill()

    def close(self) -> None:
        # no waiting for a decode under way (it may hang): its result is not needed
        self._threads.close()
        self._now.close()

    def _fill(self) -> None:
        while self._waiting and len(self._ahead) < self._read_ahead:
            page_id = next(iter(self._waiting))
            page = self._waiting.pop(page_id)
            self._images[page_id] = self._threads.submit(self._checked, page)
            self._ahead.add(page_id)

    def _checked(self, page: Page) -> Image:
        image = self._read(page)
        if image.shape[:2] != (page.height, page.width):
            raise ValueError(
                f"{page.page_id}: image is {image.shape[1]}x{image.shape[0]}, "
                f"the page says {page.width}x{page.height}"
            )
        return image

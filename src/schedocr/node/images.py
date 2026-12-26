"""Page images for the node, decoded in threads off the loop and released when their page is done.

The images held can be all the pages of several jobs (03-design §3.4), so the server limits a job's
pixels.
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
READ_AHEAD = 16  # pages read before a worker needs them


class PageImages:
    def __init__(
        self,
        read: Callable[[Page], Image],
        threads: int = READ_THREADS,
        read_ahead: int = READ_AHEAD,
    ) -> None:
        self._read = read
        self._threads = DaemonThreads("schedocr-read-ahead", threads)
        # pages needed now do not queue behind the read-ahead
        self._now = DaemonThreads("schedocr-read-now", threads)
        self._read_ahead = read_ahead
        self._images: dict[PageId, Future[Image]] = {}
        self._ahead: set[PageId] = set()  # read ahead but not asked for yet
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
        # neither waits for a decode under way, which may hang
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

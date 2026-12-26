"""Page images for the node: decoded (``schedocr.pages``) and read ahead off the loop.

Decoding happens in a small thread pool: pages are
read ahead in arrival order, at most ``READ_AHEAD`` of them not yet asked for, and a page a
worker needs that is not decoding yet is decoded in threads of its own, not queued behind
the read-ahead; the loop only waits if it is not decoded yet. Images are
released when their page is done, so memory follows the pages in flight, not the backlog;
but under earliest deadline first those can be all the pages of a job, or of several with
close deadlines (03-design §3.4), which is why the server's intake limits a job's pixels.
"""

from __future__ import annotations

import queue
import threading
from collections.abc import Callable
from concurrent.futures import Future
from functools import partial

from schedocr.core.contracts import Image
from schedocr.core.ids import PageId
from schedocr.core.jobs import Page

READ_THREADS = 4
READ_AHEAD = 16  # pages decoded before a worker needs them
# a page not decoded by then fails its job: the loop waits for it, and a decoder that hangs
# would hold up every worker (the loop's stall check cannot run meanwhile)
READ_TIMEOUT_S = 300.0


class _Decoders:
    """A few daemon threads running submitted calls, as a ThreadPoolExecutor would, except
    that a decode stuck in a library call does not hold up the interpreter's exit (the
    executor's threads are joined then, so a hung decode would keep the server from ever
    exiting)."""

    def __init__(self, threads: int, name: str) -> None:
        self._calls: queue.SimpleQueue[tuple[Future[Image], Callable[[], Image]] | None] = (
            queue.SimpleQueue()
        )
        self._threads = [
            threading.Thread(target=self._serve, name=f"{name}-{i}", daemon=True)
            for i in range(threads)
        ]
        for thread in self._threads:
            thread.start()

    def submit(self, call: Callable[[], Image]) -> Future[Image]:
        future: Future[Image] = Future()
        self._calls.put((future, call))
        return future

    def shutdown(self) -> None:
        """Pending calls are cancelled; one under way is not waited for."""
        while True:
            try:
                item = self._calls.get_nowait()
            except queue.Empty:
                break
            if item is not None:
                item[0].cancel()
        for _ in self._threads:
            self._calls.put(None)

    def _serve(self) -> None:
        while (item := self._calls.get()) is not None:
            future, call = item
            if not future.set_running_or_notify_cancel():
                continue  # cancelled while it waited
            try:
                future.set_result(call())
            except BaseException as e:  # handed to whoever waits for it
                future.set_exception(e)


class PageImages:
    """Page images of the pages in flight, decoded ahead in threads."""

    def __init__(
        self,
        read: Callable[[Page], Image],
        threads: int = READ_THREADS,
        read_ahead: int = READ_AHEAD,
    ) -> None:
        self._read = read
        self._pool = _Decoders(threads, "schedocr-render")
        # pages needed now: not behind the read-ahead
        self._now = _Decoders(threads, "schedocr-render-now")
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
            self._images[page.page_id] = self._now.submit(partial(self._checked, page))
        self._ahead.discard(page.page_id)
        self._fill()
        return self._images[page.page_id].result(timeout=READ_TIMEOUT_S)

    def release(self, page_id: PageId) -> None:
        self._waiting.pop(page_id, None)
        self._ahead.discard(page_id)
        future = self._images.pop(page_id, None)
        if future is not None:
            future.cancel()
        self._fill()

    def close(self) -> None:
        # no waiting for a decode under way (it may hang): its result is not needed
        self._pool.shutdown()
        self._now.shutdown()

    def _fill(self) -> None:
        while self._waiting and len(self._ahead) < self._read_ahead:
            page_id = next(iter(self._waiting))
            page = self._waiting.pop(page_id)
            self._images[page_id] = self._pool.submit(partial(self._checked, page))
            self._ahead.add(page_id)

    def _checked(self, page: Page) -> Image:
        image = self._read(page)
        if image.shape[:2] != (page.height, page.width):
            raise ValueError(
                f"{page.page_id}: image is {image.shape[1]}x{image.shape[0]}, "
                f"the page says {page.width}x{page.height}"
            )
        return image

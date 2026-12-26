"""Page images for people, drawn outside the server's process. Drawing a PDF page holds
Python's global lock (PyMuPDF): about 0.1 s for a scanned page, seconds for one with thousands
of lines. In the server's process the node loop would stand still meanwhile."""

from __future__ import annotations

import asyncio
import multiprocessing as mp
import os
from collections.abc import Awaitable, Callable
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool

from schedocr.lifecycle import start_child, stop_pool
from schedocr.pages import PageRef, view

Draw = Callable[[PageRef, int], Awaitable[bytes]]  # a page, its longest side at most (px)

MAX_PROCESSES = 2  # each started when first needed: a server nobody looks at has none
NICENESS = 10  # the CPU is the engine's first
STOP_TIMEOUT_S = 1.0


class PageViews:
    """Used from the HTTP server's event loop only."""

    def __init__(self) -> None:
        self._pool: ProcessPoolExecutor | None = None

    async def draw(self, ref: PageRef, max_px: int) -> bytes:
        if self._pool is None:
            self._pool = ProcessPoolExecutor(
                MAX_PROCESSES, mp_context=mp.get_context("spawn"), initializer=_init
            )
        pool = self._pool
        try:
            return await asyncio.wrap_future(pool.submit(view, ref, max_px))
        except BrokenProcessPool:  # killed, or crashed on a page: the next ones get a new pool
            if self._pool is pool:
                self._pool = None
            raise

    def close(self) -> None:
        if self._pool is not None:
            stop_pool(self._pool, STOP_TIMEOUT_S)
            self._pool = None


def _init() -> None:
    start_child()
    os.nice(NICENESS)

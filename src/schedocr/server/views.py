"""Page images for people, drawn outside the server's process. Drawing a PDF page holds
Python's global lock (PyMuPDF): about 0.1 s for a scanned page, seconds for one with thousands
of lines. In the server's process the node loop would stand still meanwhile."""

from __future__ import annotations

import asyncio
import os
from collections.abc import Awaitable, Callable
from functools import partial

from schedocr import timeouts
from schedocr.pages import PageRef, view
from schedocr.processes import Processes

Draw = Callable[[PageRef, int], Awaitable[bytes]]  # a page, its longest side at most (px)

MAX_PROCESSES = 2  # each started when first needed: a server nobody looks at has none
NICENESS = 10  # the CPU is the engine's first
STOP_TIMEOUT_S = 1.0


class PageViews:
    def __init__(self, timeout_s: float = timeouts.VIEW_S) -> None:
        self._processes = Processes(
            "page view", MAX_PROCESSES, timeout_s=timeout_s, init=partial(_nice, NICENESS)
        )

    async def draw(self, ref: PageRef, max_px: int) -> bytes:
        return await asyncio.wrap_future(self._processes.submit(view, ref, max_px))

    def close(self) -> None:
        self._processes.close(STOP_TIMEOUT_S)


def _nice(by: int) -> None:
    os.nice(by)

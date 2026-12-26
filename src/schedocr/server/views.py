"""Page images for people, drawn outside the server's process (why: ``pages.PageReader``), and
apart from those the engine needs, which do not wait for people."""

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


class PageViews:
    def __init__(self, timeout_s: float = timeouts.DRAW_S) -> None:
        self._processes = Processes(
            "page view", MAX_PROCESSES, timeout_s=timeout_s, init=partial(_nice, NICENESS)
        )

    async def draw(self, ref: PageRef, max_px: int) -> bytes:
        return await asyncio.wrap_future(self._processes.submit(view, ref, max_px))

    def close(self) -> None:
        self._processes.close()


def _nice(by: int) -> None:
    os.nice(by)

"""Page assembly off the node loop.

``ProcessAssembly`` assembles pages in CPU processes (the assembler may take seconds per page
and import heavy libraries; it must not stall the GPU loop). ``InlineAssembly`` assembles in
the calling thread (tests, debugging). Both return futures the loop polls.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from concurrent.futures import Future
from dataclasses import dataclass
from functools import partial
from typing import Protocol

from schedocr import timeouts
from schedocr.core.contracts import Image
from schedocr.processes import Processes
from schedocr.workflow.base import Assembler, NeedsTasks, PageDocument, PageOutputs

_assembler: Assembler | None = None  # one per assembly process

# a page whose process dies is assembled once more, in a new one: it may have been killed
TRIES = 2
STOP_TIMEOUT_S = 5.0


@dataclass(frozen=True, slots=True)
class Assembled:
    result: PageDocument | NeedsTasks
    time_ns: int  # assembly time, in the process that did it


class Assembly(Protocol):
    def warm_up(self) -> None:
        """Ready to assemble at once (called before a run's clock starts)."""
        ...

    def submit(self, page: PageOutputs, image: Image, final: bool) -> Future[Assembled]: ...

    def close(self) -> None: ...


class InlineAssembly:
    def __init__(self, assembler: Assembler) -> None:
        self._assembler = assembler

    def submit(self, page: PageOutputs, image: Image, final: bool) -> Future[Assembled]:
        future: Future[Assembled] = Future()
        try:
            future.set_result(_timed(self._assembler, page, image, final))
        except Exception as e:
            future.set_exception(e)
        return future

    def warm_up(self) -> None:
        pass

    def close(self) -> None:
        pass


class ProcessAssembly:
    def __init__(
        self,
        workflow: str,
        processes: int = 2,
        plugins: Sequence[str] = (),
        timeout_s: float = timeouts.ASSEMBLY_S,
    ) -> None:
        self._processes = Processes(
            "assembly",
            processes,
            timeout_s=timeout_s,
            tries=TRIES,
            init=partial(_init, workflow, tuple(plugins)),
        )

    def warm_up(self) -> None:
        self._processes.warm_up(timeouts.ASSEMBLY_START_S)

    def submit(self, page: PageOutputs, image: Image, final: bool) -> Future[Assembled]:
        return self._processes.submit(_assemble, page, image, final)

    def close(self) -> None:
        self._processes.close(STOP_TIMEOUT_S)


def _init(workflow: str, plugins: tuple[str, ...]) -> None:
    global _assembler
    from schedocr.plugins import load_plugins
    from schedocr.workflow.base import workflows

    load_plugins(plugins)
    _assembler = workflows.get(workflow)().assembler()


def _assemble(page: PageOutputs, image: Image, final: bool) -> Assembled:
    assert _assembler is not None, "assembly process not initialised"
    return _timed(_assembler, page, image, final)


def _timed(assembler: Assembler, page: PageOutputs, image: Image, final: bool) -> Assembled:
    start = time.perf_counter_ns()
    result = assembler.assemble(page, image, final=final)
    return Assembled(result, time.perf_counter_ns() - start)

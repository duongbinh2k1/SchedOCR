"""Page assembly off the node loop.

``ProcessAssembly`` assembles pages in CPU processes (the assembler may take seconds per page
and import heavy libraries; it must not stall the GPU loop). ``InlineAssembly`` assembles in
the calling thread (tests, debugging). Both return futures the loop polls. A future fails
with an error for which :func:`crashed` is true when the process holding its page died; the
page itself may not be the one that killed it.
"""

from __future__ import annotations

import importlib
import logging
import multiprocessing as mp
import os
import time
from collections.abc import Sequence
from concurrent.futures import Future, ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass
from multiprocessing.process import BaseProcess
from typing import Protocol

from schedocr.core.contracts import Image
from schedocr.workflow.base import Assembler, NeedsTasks, PageDocument, PageOutputs

log = logging.getLogger(__name__)
_assembler: Assembler | None = None  # one per assembly process

STOP_TIMEOUT_S = 5.0  # for idle processes to exit when closing, before they are terminated
WARM_UP_TIMEOUT_S = 300.0  # each process loads its workflow's assembler (seconds)
PING_S = 0.2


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


def crashed(error: BaseException) -> bool:
    """The page's assembly failed because its process died, not because of the page alone."""
    return isinstance(error, BrokenProcessPool)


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
    def __init__(self, workflow: str, processes: int = 2, plugins: Sequence[str] = ()) -> None:
        self._processes = processes
        self._args = (workflow, tuple(plugins))
        self._pool = self._new_pool()

    def _new_pool(self) -> ProcessPoolExecutor:
        return ProcessPoolExecutor(
            self._processes,
            mp_context=mp.get_context("spawn"),
            initializer=_init,
            initargs=self._args,
        )

    def warm_up(self) -> None:
        """Start every process (each loads its workflow's assembler) before the clock does."""
        pids: set[int] = set()
        give_up = time.monotonic() + WARM_UP_TIMEOUT_S
        while len(pids) < self._processes:
            if time.monotonic() > give_up:
                raise RuntimeError(
                    f"only {len(pids)} of {self._processes} assembly processes started"
                )
            # slow pings, as many as processes: one that has started takes one, so a process
            # still loading its assembler answers in a later round
            pings = [self._pool.submit(_ping) for _ in range(self._processes)]
            try:
                pids |= {f.result(timeout=max(0.0, give_up - time.monotonic())) for f in pings}
            except TimeoutError:
                continue  # reported above

    def submit(self, page: PageOutputs, image: Image, final: bool) -> Future[Assembled]:
        try:
            return self._pool.submit(_assemble, page, image, final)
        except BrokenProcessPool:
            # a process died (killed, or crashed on a page): the pages it held failed with
            # it; later pages go to fresh processes
            log.warning("an assembly process died; starting the assembly processes again")
            self._stop()
            self._pool = self._new_pool()
            return self._pool.submit(_assemble, page, image, final)

    def close(self) -> None:
        self._stop()

    def _stop(self) -> None:
        """Stop the processes without waiting on one that is stuck in a page: closing after an
        error (a hung assembler stalls the run) must not hang in turn."""
        processes = processes_of(self._pool)
        self._pool.shutdown(wait=False, cancel_futures=True)
        give_up = time.monotonic() + STOP_TIMEOUT_S
        for proc in processes:
            proc.join(timeout=max(0.0, give_up - time.monotonic()))
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=5)


def processes_of(pool: ProcessPoolExecutor) -> list[BaseProcess]:
    """The executor's processes. It does not expose them: this reads CPython's private
    ``_processes`` (a dict by pid; None once shut down), which tests/unit/test_process_pool.py
    checks, so a Python that changes it fails there and not in a run's cleanup."""
    return list((getattr(pool, "_processes", None) or {}).values())


def _ping() -> int:
    time.sleep(PING_S)
    return os.getpid()


def _init(workflow: str, plugins: tuple[str, ...]) -> None:
    global _assembler
    from schedocr.lifecycle import start_child
    from schedocr.plugins import load_builtin
    from schedocr.workflow.base import workflows

    start_child()
    load_builtin()
    for module in plugins:
        importlib.import_module(module)
    _assembler = workflows.get(workflow)().assembler()


def _assemble(page: PageOutputs, image: Image, final: bool) -> Assembled:
    assert _assembler is not None, "assembly process not initialised"
    return _timed(_assembler, page, image, final)


def _timed(assembler: Assembler, page: PageOutputs, image: Image, final: bool) -> Assembled:
    start = time.perf_counter_ns()
    result = assembler.assemble(page, image, final=final)
    return Assembled(result, time.perf_counter_ns() - start)

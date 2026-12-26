"""Child processes for calls that may crash or hang in a library (page assembly, page views).

Each process runs one call at a time, handed to it when it is free. So a process that dies,
or ends itself past the time limit, takes down the one call it was running: that call fails
(or is tried again, in a new process), and no other is touched.
"""

from __future__ import annotations

import logging
import multiprocessing as mp
import queue
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future, ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from functools import partial
from multiprocessing.process import BaseProcess
from typing import Any, TypeVar

from schedocr.lifecycle import start_child, time_limit

log = logging.getLogger(__name__)

T = TypeVar("T")


class ProcessDiedError(RuntimeError):
    """The process of this call ended (a crash, or its time limit) before it returned."""


class Processes:
    """``count`` processes, each started when first needed, or all by ``warm_up``."""

    def __init__(
        self,
        name: str,
        count: int,
        *,
        timeout_s: float,
        tries: int = 1,
        init: Callable[[], None] | None = None,
    ) -> None:
        """``init`` runs first in each process. A call that kills its process is made up to
        ``tries`` times in all."""
        self._name = name
        self._timeout_s = timeout_s
        self._tries = tries
        self._init = init
        self._calls: queue.SimpleQueue[tuple[Future[Any], Callable[[], Any]] | None] = (
            queue.SimpleQueue()
        )
        self._lock = threading.Lock()  # of the two below: close() against a new process
        self._closed = False
        self._processes = [self._new() for _ in range(count)]
        for i in range(count):  # daemon threads: a stuck call does not hold up our exit
            threading.Thread(target=self._serve, args=(i,), name=f"{name}-{i}", daemon=True).start()

    def submit(self, call: Callable[..., T], *args: Any) -> Future[T]:
        future: Future[T] = Future()
        self._calls.put((future, partial(call, *args)))
        return future

    def warm_up(self, timeout_s: float) -> None:
        """Start every process, and wait until each has run ``init``."""
        give_up = time.monotonic() + timeout_s
        for started in [p.submit(_nothing) for p in self._processes]:
            try:
                started.result(timeout=max(0.0, give_up - time.monotonic()))
            except (BrokenProcessPool, TimeoutError) as e:
                raise RuntimeError(f"a {self._name} process did not start: {e!r}") from e

    def close(self, timeout_s: float) -> None:
        """Calls that wait are cancelled. Idle processes have ``timeout_s`` to exit; one that
        is stuck in a call is terminated."""
        with self._lock:
            self._closed = True
        while True:
            try:
                item = self._calls.get_nowait()
            except queue.Empty:
                break
            if item is not None:
                item[0].cancel()
        children = self.children()
        for process in self._processes:
            self._calls.put(None)
            process.shutdown(wait=False, cancel_futures=True)
        give_up = time.monotonic() + timeout_s
        for child in children:
            child.join(timeout=max(0.0, give_up - time.monotonic()))
            if child.is_alive():
                child.terminate()
                child.join(timeout=5)

    def children(self) -> list[BaseProcess]:
        """The processes that run. An executor does not expose them: this reads CPython's
        private ``_processes`` (a dict by pid; None once shut down), which
        tests/unit/test_processes.py checks, so a Python that changes it fails there and not
        in a server's cleanup."""
        return [c for p in self._processes for c in (getattr(p, "_processes", None) or {}).values()]

    def _new(self) -> ProcessPoolExecutor:
        """One process: an executor of one starts it, pickles to and from it, and notices its
        end."""
        return ProcessPoolExecutor(
            1, mp_context=mp.get_context("spawn"), initializer=_start, initargs=(self._init,)
        )

    def _serve(self, i: int) -> None:
        while (item := self._calls.get()) is not None:
            future, call = item
            if not future.set_running_or_notify_cancel():
                continue  # cancelled while it waited
            try:
                future.set_result(self._run(i, call))
            except BaseException as e:  # handed to whoever waits for it
                future.set_exception(e)

    def _run(self, i: int, call: Callable[[], Any]) -> Any:
        for _ in range(self._tries):
            try:
                return self._processes[i].submit(_limited, self._timeout_s, call).result()
            except BrokenProcessPool:
                with self._lock:
                    if self._closed:
                        raise ProcessDiedError("closed") from None
                    log.warning("a %s process died; starting another", self._name)
                    self._processes[i].shutdown(wait=False)
                    self._processes[i] = self._new()
        times = "" if self._tries == 1 else f" {self._tries} times"
        # what killed it is not known here: its last words are in the log
        raise ProcessDiedError(f"its {self._name} process died{times} (see the server log)")


def _start(init: Callable[[], None] | None) -> None:
    start_child()
    if init is not None:
        init()


def _nothing() -> None:
    pass


def _limited(timeout_s: float, call: Callable[[], Any]) -> Any:
    with time_limit(timeout_s):
        return call()

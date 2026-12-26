"""Child processes for calls that may crash or hang in a library (page assembly, PDFs, page
views).

Each process runs one call at a time, handed to it when it is free. So a process that dies,
or ends itself past the time limit, takes down the one call it was running: that call fails
(or is tried again, in a new process), and no other is touched.

``in_new_process`` is for the other kind: a call that needs a process nobody has used yet.
"""

from __future__ import annotations

import logging
import multiprocessing as mp
import time
from collections.abc import Callable
from concurrent.futures import Future, ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from multiprocessing.process import BaseProcess
from typing import Any, TypeVar

from schedocr import timeouts
from schedocr.lifecycle import end, exit_with_parent, start_child, time_limit
from schedocr.threads import DaemonThreads

log = logging.getLogger(__name__)

T = TypeVar("T")


class ProcessDiedError(RuntimeError):
    """The process of this call ended (a crash, or its time limit) before it returned."""


class Processes(DaemonThreads):
    """``count`` processes, each started when first needed, or all by ``warm_up``. Each has a
    thread here, which hands it a call and waits."""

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
        self._processes = [self._new() for _ in range(count)]
        super().__init__(name, count)

    def warm_up(self, timeout_s: float) -> None:
        """Start every process, and wait until each has run ``init``."""
        give_up = time.monotonic() + timeout_s
        for started in [self._hand_over(i, _nothing) for i in range(len(self._processes))]:
            try:
                started.result(timeout=max(0.0, give_up - time.monotonic()))
            except (BrokenProcessPool, TimeoutError) as e:
                raise RuntimeError(f"the {self._name} process did not start: {e!r}") from e

    def close(self) -> None:
        """Calls that wait are cancelled. Idle processes exit; one that is stuck in a call is
        terminated."""
        super().close()  # from here on none is started (_hand_over)
        children = self.children()
        for process in self._processes:
            process.shutdown(wait=False, cancel_futures=True)
        give_up = time.monotonic() + timeouts.EXIT_S
        for child in children:
            child.join(timeout=max(0.0, give_up - time.monotonic()))
            end(child)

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

    def _run(self, i: int, call: Callable[[], Any]) -> Any:
        for _ in range(self._tries):
            try:
                return self._hand_over(i, call).result()
            except BrokenProcessPool as e:
                # what killed it is not known here: its last words are in the log. There is a
                # cause if it did not die, but sent back what cannot be read
                if not self._closed:  # else it was ended by close()
                    log.warning("the %s process died (%s)", self._name, e.__cause__ or "a crash")
        times = "" if self._tries == 1 else f" {self._tries} times"
        raise ProcessDiedError(f"its {self._name} process died{times} (see the server log)")

    def _hand_over(self, i: int, call: Callable[[], Any]) -> Future[Any]:
        """Give process ``i`` the call; a new one, if it has died since its last. Under the
        lock: this may start a process, which ``close`` must either prevent or see."""
        with self._lock:
            if self._closed:
                raise ProcessDiedError("closed")
            try:
                return self._processes[i].submit(_limited, self._timeout_s, call)
            except BrokenProcessPool:
                self._processes[i] = self._new()
                return self._processes[i].submit(_limited, self._timeout_s, call)


def in_new_process(call: Callable[..., T], *args: object) -> T:
    """``call(*args)`` in a process that does nothing else: a runtime can be configured only
    once, before its framework is loaded. ``BrokenProcessPool`` if it dies."""
    spawn = mp.get_context("spawn")
    with ProcessPoolExecutor(1, mp_context=spawn, initializer=exit_with_parent) as process:
        return process.submit(call, *args).result()


def _start(init: Callable[[], None] | None) -> None:
    start_child()
    if init is not None:
        init()


def _nothing() -> None:
    pass


def _limited(timeout_s: float, call: Callable[[], Any]) -> Any:
    with time_limit(timeout_s):
        return call()

"""Threads that run submitted calls, for calls that may never return."""

from __future__ import annotations

import queue
import threading
from collections.abc import Callable
from concurrent.futures import Future
from functools import partial
from typing import Any, TypeVar

T = TypeVar("T")


class DaemonThreads:
    """``count`` threads, as of a ThreadPoolExecutor, but one stuck in a library call does not
    hold up the interpreter's exit: an executor's threads are joined then, so a server with a
    call that hangs would never exit."""

    def __init__(self, name: str, count: int) -> None:
        self._calls: queue.SimpleQueue[tuple[Future[Any], Callable[[], Any]] | None] = (
            queue.SimpleQueue()
        )
        self._count = count
        self._lock = threading.Lock()  # of the next: nothing is submitted once closed
        self._closed = False
        for i in range(count):
            threading.Thread(target=self._serve, args=(i,), name=f"{name}-{i}", daemon=True).start()

    def submit(self, call: Callable[..., T], *args: Any) -> Future[T]:
        future: Future[T] = Future()
        with self._lock:
            if self._closed:
                raise RuntimeError("closed")
            self._calls.put((future, partial(call, *args)))
        return future

    def close(self) -> None:
        """Calls that wait are cancelled; one under way is not waited for."""
        with self._lock:
            self._closed = True
        while True:
            try:
                item = self._calls.get_nowait()
            except queue.Empty:
                break
            if item is not None:
                item[0].cancel()
        for _ in range(self._count):
            self._calls.put(None)

    def _run(self, i: int, call: Callable[[], Any]) -> Any:
        """What thread ``i`` does with a call."""
        return call()

    def _serve(self, i: int) -> None:
        while (item := self._calls.get()) is not None:
            self._make(i, *item)
            del item  # with its result (a page's image, say), while the thread waits

    def _make(self, i: int, future: Future[Any], call: Callable[[], Any]) -> None:
        if not future.set_running_or_notify_cancel():
            return  # cancelled while it waited
        try:
            future.set_result(self._run(i, call))
        except BaseException as e:  # handed to whoever waits for it
            future.set_exception(e)

"""The uvicorn server; on a signal, the node first finishes its jobs."""

from __future__ import annotations

import logging
import os
import signal
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from types import FrameType

import uvicorn
from starlette.types import ASGIApp

log = logging.getLogger(__name__)

STOP_SIGNALS = (signal.SIGINT, signal.SIGTERM)


class Server(uvicorn.Server):
    """On the first SIGINT or SIGTERM the node takes no more jobs, and HTTP keeps answering until
    it has finished those it has. A second signal stops HTTP, a third stops waiting for open
    requests. Once HTTP has stopped, a signal aborts.

    The handler only sets flags, as the main thread may be writing to stderr or holding the
    queue's lock. ``on_tick``, called every 0.1 s, does the work."""

    def __init__(self, app: ASGIApp, stop_taking_jobs: Callable[[], None]):
        # log_config=None: ``log.setup_logging`` formats uvicorn's loggers too
        super().__init__(uvicorn.Config(app, log_level="warning", log_config=None))
        self._stop_taking_jobs = stop_taking_jobs
        self._signalled = False
        self._draining = False

    def stop(self, grace_s: int | None = None) -> None:
        """Take no more requests; exit once the open ones are answered, or after ``grace_s``."""
        self.config.timeout_graceful_shutdown = grace_s
        self.should_exit = True

    def handle_exit(self, sig: int, frame: FrameType | None) -> None:
        if self.should_exit:  # the third signal
            self.force_exit = True
        elif self._signalled:
            self.should_exit = True
        else:
            self._signalled = True

    async def on_tick(self, counter: int) -> bool:
        if self._signalled and not self._draining:
            self._draining = True
            log.info("stopping: finishing the jobs in flight")
            self._stop_taking_jobs()
        return bool(await super().on_tick(counter))

    @contextmanager
    def capture_signals(self) -> Iterator[None]:
        # uvicorn's own re-raises the signal on exit, before the jobs have finished
        for s in STOP_SIGNALS:
            signal.signal(s, self.handle_exit)
        try:
            yield
        finally:
            # the default KeyboardInterrupt would close the workers' sockets under the node thread
            for s in STOP_SIGNALS:
                signal.signal(s, _abort)


def _abort(sig: int, frame: FrameType | None) -> None:
    """Exit at once. Output files may end mid-record; the children exit with this process
    (``lifecycle.exit_with_parent``). A raw write, as logging is not safe in a signal handler."""
    os.write(2, f"aborted (signal {sig}) while finishing the jobs in flight\n".encode())
    os._exit(128 + sig)

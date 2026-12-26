"""The HTTP server (uvicorn), and how signals stop it: the node first finishes its jobs."""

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
    """On the first SIGINT or SIGTERM the node stops taking jobs and finishes those it
    has, while the HTTP side keeps answering (status, results); the server exits once
    the node is done. A second signal stops the HTTP side; a third stops it without
    waiting for requests still open; once it has stopped, a signal aborts (the workers
    exit with the server).

    The signal handler only notes the signal: the main thread may be anywhere, inside a
    write to stderr or holding the job queue's lock, so the work (a log line, closing
    the queue) is done on the server's next tick (every 0.1 s), in its event loop."""

    def __init__(self, app: ASGIApp, stop_taking_jobs: Callable[[], None]):
        # log_config=None: uvicorn's own loggers go through ``log.setup_logging``'s, in the
        # same format; warnings and errors only
        super().__init__(uvicorn.Config(app, log_level="warning", log_config=None))
        self._stop_taking_jobs = stop_taking_jobs
        self._signalled = False
        self._draining = False

    def stop(self, grace_s: int | None = None) -> None:
        """Stop taking requests, and exit once those still open are answered, or after
        ``grace_s``."""
        self.config.timeout_graceful_shutdown = grace_s
        self.should_exit = True

    def handle_exit(self, sig: int, frame: FrameType | None) -> None:
        if self.should_exit:  # a third: uvicorn stops waiting for open connections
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
            # until the node has drained, one more signal aborts at once: the default
            # KeyboardInterrupt would close the workers' sockets under the node thread
            for s in STOP_SIGNALS:
                signal.signal(s, _abort)


def _abort(sig: int, frame: FrameType | None) -> None:
    """Exit now, without closing anything: the children exit with this process
    (lifecycle.exit_with_parent); output files may end mid-record. A signal handler: no
    logging (the main thread may be inside a write to stderr), one raw write."""
    os.write(2, f"aborted (signal {sig}) while finishing the jobs in flight\n".encode())
    os._exit(128 + sig)

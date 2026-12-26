"""What every child process (worker, assembly, PDF, page view) does: it ends with the node that
started it, leaves Ctrl-C to it, and does not hang forever in a library; and how it is ended.

``daemon=True`` only cleans up children when the node exits normally; a node killed at once
(SIGKILL, a crash) would leave workers holding their VRAM and waiting for commands forever.
"""

from __future__ import annotations

import faulthandler
import logging
import multiprocessing
import os
import signal
import sys
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from multiprocessing import connection
from multiprocessing.process import BaseProcess

from schedocr import timeouts

log = logging.getLogger(__name__)

CHECK_EVERY_S = 1.0


def start_child() -> None:
    """Call first in a child process: it ends with the node, and leaves Ctrl-C
    to the node. A terminal sends SIGINT to the whole process group; ``serve`` drains its
    jobs on it, ``parse`` stops; either way the node stops its children itself. Its log
    lines take the server's format."""
    from schedocr.logs import log_to

    signal.signal(signal.SIGINT, signal.SIG_IGN)
    log_to()
    # INFO from libraries that log through the root logger stays out of the server's log
    # (PaddleX and PaddleOCR have handlers of their own)
    logging.getLogger().setLevel(logging.WARNING)
    logging.getLogger("schedocr").setLevel(logging.INFO)
    exit_with_parent()


def exit_with_parent(check_every_s: float = CHECK_EVERY_S) -> None:
    """Exit this process (at once, status 1) once its parent is gone; call it early in a
    child process."""
    # the node that started us, even if it is already gone by now
    started_by = multiprocessing.parent_process()
    parent = started_by.pid if started_by is not None and started_by.pid else os.getppid()

    def watch() -> None:
        while os.getppid() == parent:  # an orphan is re-parented, so its parent id changes
            time.sleep(check_every_s)
        os._exit(1)

    threading.Thread(target=watch, name="exit-with-parent", daemon=True).start()


@contextmanager
def time_limit(seconds: float) -> Iterator[None]:
    """For a call in a child process that may hang in a library, where no Python code could
    interrupt it: past ``seconds`` the process ends at once (status 1), with every thread's
    traceback on stderr, and whoever started it deals with a dead process as after any
    crash. One at a time per process."""
    # a process started with its stderr closed has none
    with open(os.devnull, "w") if sys.stderr is None else nullcontext(sys.stderr) as out:
        faulthandler.dump_traceback_later(seconds, exit=True, file=out)
        try:
            yield
        finally:
            faulthandler.cancel_dump_traceback_later()


def end(process: BaseProcess) -> None:
    """End a child for good: terminated, killed if it does not exit (stuck in a driver call,
    say)."""
    if not _exited(process, 0):
        process.terminate()
    if not _exited(process, timeouts.EXIT_S):
        process.kill()
    if _exited(process, timeouts.EXIT_S):
        process.join()  # at once: only its exit status is left to collect
    else:  # in an uninterruptible call: it goes when the call returns
        # it may keep device memory (the next run then finds the GPU busy) and hold up
        # this process's exit
        log.error("%s did not exit after SIGKILL; it may hold device memory", process.name)


def _exited(process: BaseProcess, within_s: float) -> bool:
    """Whether the child is gone. Not by ``is_alive`` alone: that asks for the exit status, and
    calls a child alive whose status another thread (an executor's, say) is just collecting.
    Nor by the sentinel alone, a pipe that a process the child started may still hold."""
    return bool(connection.wait([process.sentinel], within_s)) or not process.is_alive()

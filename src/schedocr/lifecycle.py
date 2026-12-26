"""How child processes start, end with their parent, and are stopped.

``daemon=True`` is not enough: a node that is killed would leave workers holding their VRAM.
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
    """Call first in a child process: it ends with the node and logs in the server's format.
    It ignores Ctrl-C, which a terminal sends to the whole group: the node stops its children."""
    from schedocr.logs import log_to

    signal.signal(signal.SIGINT, signal.SIG_IGN)
    log_to()
    # keeps INFO from libraries that use the root logger out of the server's log
    logging.getLogger().setLevel(logging.WARNING)
    logging.getLogger("schedocr").setLevel(logging.INFO)
    exit_with_parent()


def exit_with_parent(check_every_s: float = CHECK_EVERY_S) -> None:
    """Exit with status 1 once the parent is gone; call it early in a child process."""
    # not getppid() alone: the parent may already be gone
    started_by = multiprocessing.parent_process()
    parent = started_by.pid if started_by is not None and started_by.pid else os.getppid()

    def watch() -> None:
        while os.getppid() == parent:  # an orphan gets a new parent id
            time.sleep(check_every_s)
        os._exit(1)

    threading.Thread(target=watch, name="exit-with-parent", daemon=True).start()


@contextmanager
def time_limit(seconds: float) -> Iterator[None]:
    """End the process past ``seconds``, with status 1 and every thread's traceback on stderr.
    For library calls that Python cannot interrupt. One at a time per process."""
    # stderr is None in a process started with it closed
    with open(os.devnull, "w") if sys.stderr is None else nullcontext(sys.stderr) as out:
        faulthandler.dump_traceback_later(seconds, exit=True, file=out)
        try:
            yield
        finally:
            faulthandler.cancel_dump_traceback_later()


def end(process: BaseProcess) -> None:
    """Terminate a child, and kill it if it does not exit."""
    if not _exited(process, 0):
        process.terminate()
    if not _exited(process, timeouts.EXIT_S):
        process.kill()
    if _exited(process, timeouts.EXIT_S):
        process.join()  # only collects the exit status
    else:  # in an uninterruptible call; it may hold up our exit too
        log.error("%s did not exit after SIGKILL; it may hold device memory", process.name)


def _exited(process: BaseProcess, within_s: float) -> bool:
    """Whether the child is gone. ``is_alive`` is wrong while another thread collects the exit
    status, and the sentinel is a pipe that a process the child started may still hold."""
    return bool(connection.wait([process.sentinel], within_s)) or not process.is_alive()

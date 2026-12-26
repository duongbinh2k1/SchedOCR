"""Child processes (workers, assembly, page views) end with the node that started them, and leave
Ctrl-C to it.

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
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager, nullcontext
from multiprocessing.process import BaseProcess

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


def stop_pool(pool: ProcessPoolExecutor, timeout_s: float) -> None:
    """Stop the processes without waiting on one that is stuck in a page: closing after an
    error (a hung assembler stalls the run) must not hang in turn. Idle ones have
    ``timeout_s`` to exit before they are terminated."""
    processes = processes_of(pool)
    pool.shutdown(wait=False, cancel_futures=True)
    give_up = time.monotonic() + timeout_s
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

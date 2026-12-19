"""Child processes (workers, assembly) end with the node that started them, and leave
Ctrl-C to it.

``daemon=True`` only cleans up children when the node exits normally; a node killed at once
(SIGKILL, a crash) would leave workers holding their VRAM and waiting for commands forever.
"""

from __future__ import annotations

import logging
import multiprocessing
import os
import signal
import threading
import time

CHECK_EVERY_S = 1.0


def start_child() -> None:
    """Call first in a worker or assembly process: it ends with the node, and leaves Ctrl-C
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

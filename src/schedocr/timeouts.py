"""Every time limit of a node, in seconds (02-architecture §2.5).

A call past its limit ends its process. It is tried once more, unless it is a PDF page, and then
its job fails. All of that must fit within the stall limits (tests/unit/test_timeouts.py).
"""

from __future__ import annotations

ASSEMBLY_S = 120  # of one page; 8 s at most in E0-E3
BATCH_S = 600  # or an eviction; the longest batch of E0-E3 took 37 s
LOAD_S = 900  # takes seconds, unless the weights must be downloaded
DRAW_S = 60  # of one page, or the sizes of a PDF's pages

# The node loop waits this long for a page a worker needs, then the page's job fails. A PDF page
# may first wait for those read ahead, which may all hang.
PAGE_READ_S = 150

WORKER_START_S = LOAD_S + 100  # a worker loads one model before it is ready
ASSEMBLY_START_S = 300
WORKER_STOP_S = 30  # past that, a worker told to stop is terminated
EXIT_S = 5  # for a process that is done, or was terminated
LAST_ANSWERS_S = 5  # for the server's open requests once the node has failed

# Work pending and nothing happening for this long: the node stops with an error.
STALL_S = 300
BUSY_STALL_S = 1800  # ... while a worker runs a command or starts

# A worker that keeps dying is left down. Only this ends a load or a start that always hangs, so
# MAX_RESTARTS of them must fit in the window.
MAX_RESTARTS = 3  # within any RESTART_WINDOW_S
RESTART_WINDOW_S = 3600

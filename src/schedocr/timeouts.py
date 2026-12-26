"""Every time limit of a node, in seconds. They depend on one another (02-architecture §2.5;
tests/unit/test_timeouts.py checks the relations).

Nothing in Python can interrupt a call that hangs in a library. So such a call runs in a
process that ends itself past its limit (``lifecycle.time_limit``), which is then handled as a
crash: tried once more, and then its job fails. All of that must have happened before the node
concludes that nothing moves any more and stops.
"""

from __future__ import annotations

# A call past its limit ends its process.
ASSEMBLY_S = 120  # of one page; 8 s at most in E0-E3
BATCH_S = 600  # or an eviction; the longest batch of E0-E3 took 37 s
LOAD_S = 900  # seconds, unless the model's weights have to be downloaded first
VIEW_S = 60  # one page drawn for a person

# The node loop itself waits for a page a worker needs; past this the page's job fails.
PAGE_READ_S = 120

WORKER_START_S = LOAD_S + 100  # a worker loads one model before it is ready
ASSEMBLY_START_S = 300
WORKER_STOP_S = 30  # past that, a worker told to stop is terminated

# Work pending and nothing happening for this long: the node stops with an error.
STALL_S = 300
BUSY_STALL_S = 1800  # ... while a worker runs a command or starts

# A worker that keeps dying is left down. A load (or a start) that hangs every time fails no
# job, so only this ends it: that many of them must fit in the window.
MAX_RESTARTS = 3  # within any RESTART_WINDOW_S
RESTART_WINDOW_S = 3600

"""Event names and the event record (03-design §3.13).

Producers (planner, node, workers) build :class:`Event` values; only the event log writer
does I/O. Fields use internal units: ``*_ns`` nanoseconds, ``*_bytes`` bytes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class Ev(StrEnum):
    RUN_START = "run_start"
    RUN_END = "run_end"
    JOB_ARRIVED = "job_arrived"
    JOB_ADMITTED = "job_admitted"
    JOB_REJECTED = "job_rejected"
    LOAD = "load"
    EVICT = "evict"
    BATCH_START = "batch_start"
    BATCH_DONE = "batch_done"
    OOM = "oom"
    PLACEMENT = "placement"
    ASSEMBLY = "assembly"
    PAGE_DONE = "page_done"
    JOB_DONE = "job_done"
    JOB_FAILED = "job_failed"
    WORKER_DIED = "worker_died"
    WORKER_RESTARTED = "worker_restarted"
    STALLED = "stalled"
    # dispatcher (phase 2)
    JOB_ROUTED = "job_routed"
    NODE_UP = "node_up"
    NODE_DOWN = "node_down"


@dataclass(frozen=True, slots=True)
class Event:
    ev: Ev
    ts_ns: int
    fields: dict[str, Any] = field(default_factory=dict)

    def record(self, run_id: str) -> dict[str, Any]:
        """The flat dict written to the log; field names must not shadow the header."""
        clash = {"ev", "ts_ns", "run_id"} & self.fields.keys()
        if clash:
            raise ValueError(f"event field names reserved: {sorted(clash)}")
        return {"ev": str(self.ev), "ts_ns": self.ts_ns, "run_id": run_id, **self.fields}

"""Event names and the event record (03-design §3.13). Fields in ``*_ns`` are nanoseconds, in
``*_bytes`` bytes."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class Ev(StrEnum):
    RUN_START = "run_start"
    RUN_END = "run_end"
    JOB_ARRIVED = "job_arrived"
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
    QUEUES = "queues"


@dataclass(frozen=True, slots=True)
class Event:
    ev: Ev
    ts_ns: int
    fields: dict[str, Any] = field(default_factory=dict)

    def record(self, run_id: str) -> dict[str, Any]:
        """The flat dict written to the log."""
        clash = {"ev", "ts_ns", "run_id"} & self.fields.keys()
        if clash:
            raise ValueError(f"event field names reserved: {sorted(clash)}")
        return {"ev": str(self.ev), "ts_ns": self.ts_ns, "run_id": run_id, **self.fields}

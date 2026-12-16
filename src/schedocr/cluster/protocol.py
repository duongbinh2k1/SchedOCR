"""Messages between the dispatcher (ROUTER socket) and nodes (DEALER sockets, identity = node
name). Pickled like worker messages: the link is between our own processes or machines (over
an SSH tunnel for rented GPUs), never exposed to clients."""

from __future__ import annotations

import pickle
from dataclasses import dataclass

from schedocr.core.ids import PageId
from schedocr.core.jobs import Job
from schedocr.core.report import NodeReport
from schedocr.node.render import PageRef


@dataclass(frozen=True, slots=True)
class Assign:
    """Run this job; its deadline is ``remaining_ns`` from receipt (clocks differ by node)."""

    job: Job
    remaining_ns: int
    refs: dict[PageId, PageRef]


@dataclass(frozen=True, slots=True)
class Stop:
    """No more jobs: finish the ones held, then exit."""


@dataclass(frozen=True, slots=True)
class Report:
    report: NodeReport


@dataclass(frozen=True, slots=True)
class Ended:
    """Sent again with every report until acknowledged: the dispatcher may have been down."""

    job: str
    how: str  # job_done, job_failed or job_rejected
    ago_ns: int = 0  # how long before sending it ended (node clocks differ, durations do not)


@dataclass(frozen=True, slots=True)
class Ack:
    job: str


Message = Assign | Stop | Report | Ended | Ack


def encode(message: Message) -> bytes:
    return pickle.dumps(message, protocol=5)


def decode(data: bytes) -> Message:
    message = pickle.loads(data)
    if not isinstance(message, Assign | Stop | Report | Ended | Ack):
        raise TypeError(f"not a cluster message: {type(message).__name__}")
    return message

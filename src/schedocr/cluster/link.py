"""The node side of the dispatcher link: an intake whose jobs come from the dispatcher."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

import zmq

from schedocr.cluster.protocol import Assign, Ended, Report, Stop, decode, encode
from schedocr.core.ids import JobId, PageId
from schedocr.core.jobs import Job
from schedocr.core.report import NodeReport
from schedocr.node.render import PageRef

REPORT_EVERY_NS = 1_000_000_000
POLL_MS = 50  # longest delay between a job's routing and its arrival at the node


class DispatcherLink:
    def __init__(
        self,
        address: str,
        node: str,
        refs: dict[PageId, PageRef],
        report_every_ns: int = REPORT_EVERY_NS,
    ) -> None:
        self._refs = refs
        self._report_every_ns = report_every_ns
        self._next_report = 0
        self._stopped = False
        self._ctx = zmq.Context()
        self._sock = self._ctx.socket(zmq.DEALER)
        self._sock.setsockopt(zmq.IDENTITY, node.encode())
        self._sock.setsockopt(zmq.LINGER, 1000)
        self._sock.connect(address)

    @property
    def finished(self) -> bool:
        return self._stopped

    def poll(self, now_ns: int, report: Callable[[], NodeReport]) -> list[Job]:
        if now_ns >= self._next_report:
            self._sock.send(encode(Report(report())))
            self._next_report = now_ns + self._report_every_ns
        jobs = []
        while self._sock.poll(0):
            message = decode(self._sock.recv())
            if isinstance(message, Assign):
                self._refs.update(message.refs)
                deadline = now_ns + max(0, message.remaining_ns)
                jobs.append(replace(message.job, arrival_ns=now_ns, deadline_ns=deadline))
            elif isinstance(message, Stop):
                self._stopped = True
        return jobs

    def wait_ms(self, now_ns: int) -> int:
        return max(0, min(POLL_MS, (self._next_report - now_ns) // 1_000_000))

    def ended(self, job_id: JobId, how: str, now_ns: int) -> None:
        self._sock.send(encode(Ended(str(job_id), how)))

    def close(self) -> None:
        self._sock.close()
        self._ctx.term()

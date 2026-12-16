"""The node side of the dispatcher link: an intake whose jobs come from the dispatcher."""

from __future__ import annotations

import contextlib
from collections.abc import Callable
from dataclasses import replace

import zmq

from schedocr.cluster.protocol import Ack, Assign, Ended, Message, Report, Stop, decode, encode
from schedocr.core.ids import JobId, PageId
from schedocr.core.jobs import Job
from schedocr.core.report import NodeReport
from schedocr.node.render import PageRef

REPORT_EVERY_NS = 1_000_000_000
POLL_MS = 50  # longest delay between a job's routing and its arrival at the node
SEND_QUEUE = 50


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
        self._held: set[str] = set()  # jobs assigned here and not ended
        self._unacked: dict[str, tuple[str, int]] = {}  # job -> (how, node time it ended)
        self._ctx = zmq.Context()
        self._sock = self._ctx.socket(zmq.DEALER)
        self._sock.setsockopt(zmq.IDENTITY, node.encode())
        self._sock.setsockopt(zmq.LINGER, 1000)
        # while the dispatcher is down, at most this many messages wait for it; later ones are
        # dropped (endings are sent again until acknowledged, reports every second)
        self._sock.setsockopt(zmq.SNDHWM, SEND_QUEUE)
        self._sock.connect(address)

    @property
    def finished(self) -> bool:
        return self._stopped

    def poll(self, now_ns: int, report: Callable[[], NodeReport]) -> list[Job]:
        jobs = []
        while self._sock.poll(0):
            message = decode(self._sock.recv())
            if isinstance(message, Assign):
                job_id = str(message.job.job_id)
                if job_id in self._held or job_id in self._unacked:
                    continue  # routed here again by a dispatcher that lost track of it
                self._held.add(job_id)
                self._refs.update(message.refs)
                # its real deadline, even one already past, so EDF orders it as it would
                # have been ordered where it came from
                # (arrival moved with it: a job late on arrival arrived in the past)
                deadline = now_ns + message.remaining_ns
                arrival = deadline - (message.job.deadline_ns - message.job.arrival_ns)
                jobs.append(replace(message.job, arrival_ns=arrival, deadline_ns=deadline))
            elif isinstance(message, Ack):
                self._unacked.pop(message.job, None)
            elif isinstance(message, Stop):
                self._stopped = True
        if now_ns >= self._next_report:
            self._send(Report(report()))
            for job, (how, at) in self._unacked.items():
                self._send(Ended(job, how, now_ns - at))
            self._next_report = now_ns + self._report_every_ns
        return jobs

    def wait_ms(self, now_ns: int) -> int:
        return max(0, min(POLL_MS, (self._next_report - now_ns) // 1_000_000))

    def ended(self, job_id: JobId, how: str, now_ns: int) -> None:
        self._held.discard(str(job_id))
        self._unacked[str(job_id)] = (how, now_ns)
        self._send(Ended(str(job_id), how))

    def _send(self, message: Message) -> None:
        """Without blocking: the node's loop must go on while the dispatcher is down."""
        with contextlib.suppress(zmq.Again):
            self._sock.send(encode(message), zmq.NOBLOCK)

    def close(self) -> None:
        self._sock.close()
        self._ctx.term()

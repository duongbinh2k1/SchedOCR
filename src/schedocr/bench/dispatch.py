"""The dispatcher process: replays a trace, routes each job to a node and records how jobs
end on its own clock, so latency and on-time counts include routing and any re-routing.

``out/`` gets ``config.json`` and ``events.jsonl``; each node writes its own result directory.
"""

from __future__ import annotations

import json
import logging
import time
from collections import deque
from collections.abc import Sequence
from pathlib import Path

import zmq

from schedocr.bench.provenance import provenance
from schedocr.bench.replay import prepare_out, trace_arrivals
from schedocr.bench.trace import Trace
from schedocr.cluster.link import REPORT_EVERY_NS
from schedocr.cluster.protocol import Ack, Assign, Ended, Message, Report, Stop, decode, encode
from schedocr.core.events import Ev, Event
from schedocr.core.ids import PageId
from schedocr.core.jobs import Job
from schedocr.dispatch.dispatcher import DOWN_AFTER_NS, Dispatcher
from schedocr.dispatch.routing import ROUTERS
from schedocr.eventlog import EventLog, read_events
from schedocr.node.intake import Arrival
from schedocr.node.render import PageRef

log = logging.getLogger(__name__)

POLL_MS = 20
ALL_DOWN_GIVE_UP_NS = 60_000_000_000  # with every node down this long, the run stops
ENDS = {str(e): e for e in (Ev.JOB_DONE, Ev.JOB_FAILED, Ev.JOB_REJECTED)}


def dispatch_trace(
    trace: Trace,
    pages_root: Path,
    nodes: Sequence[str],
    router: str,
    bind: str,
    out: Path,
    overwrite: bool = False,
    wait_for_nodes_s: float = 900.0,
    down_after_ns: int = DOWN_AFTER_NS,
    resume: bool = False,
) -> None:
    """Replay ``trace`` through the nodes. ``resume``: this dispatcher replaces one that
    died; it goes on with the trace on the same clock, skips the jobs its log shows ended and
    learns from the nodes' reports which of the others they hold."""
    arrivals, refs = trace_arrivals(trace, pages_root)
    jobs = {str(a.job.job_id): a.job for a in arrivals}
    dispatcher = Dispatcher(ROUTERS[router](), nodes, down_after_ns)
    pending = deque(arrivals)
    if resume:
        config = json.loads((out / "config.json").read_text(encoding="utf-8"))
        logged = list(read_events(out / "events.jsonl"))
        dispatcher.restore_ended(e["job"] for e in logged if e["ev"] in ENDS)
        arrived = {e["job"] for e in logged if e["ev"] == Ev.JOB_ARRIVED}
        start_ns: int | None = time.monotonic_ns() - (
            time.time_ns() - config["clock_start_unix_ns"]
        )
    else:
        prepare_out(out, overwrite)
        config = {
            "router": router,
            "nodes": list(nodes),
            "bind": bind,
            "trace": dict(trace.meta),
            **provenance(),
        }
        start_ns = None  # the clock starts once every node is up
    ctx = zmq.Context()
    sock = ctx.socket(zmq.ROUTER)
    sock.setsockopt(zmq.LINGER, 1000)
    sock.setsockopt(zmq.ROUTER_HANDOVER, 1)  # a node that reconnects takes its name back
    sock.bind(bind)
    try:
        with EventLog(out / "events.jsonl", out.name) as events:
            session = _Session(sock, dispatcher, jobs, refs, events, start_ns)
            if resume:
                # the jobs due by now are submitted before the nodes report, so that their
                # reports can claim the ones they hold; arrivals already logged are not
                # logged again
                now = session.now()
                while pending and pending[0].at_ns <= now:
                    dispatcher.submit(pending.popleft().job, now)
                events.write_all(
                    e for e in dispatcher.take_events() if e.fields["job"] not in arrived
                )
                # a node that died meanwhile never reports: go on with the ones that do; wait
                # at least one report period, for the endings nodes send again
                session.wait_for_nodes(
                    set(nodes), down_after_ns / 1e9, give_up=False, at_least_ns=2 * REPORT_EVERY_NS
                )
            else:
                session.wait_for_nodes(set(nodes), wait_for_nodes_s)
                session.start_clock()
                config["clock_start_unix_ns"] = time.time_ns()
                (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
            session.run(pending)
        for node in nodes:
            sock.send_multipart([node.encode(), encode(Stop())])
    finally:
        sock.close()
        ctx.term()


class _Session:
    """One dispatcher's run: the clock, the socket, and what every message does."""

    def __init__(
        self,
        sock: zmq.Socket[bytes],
        dispatcher: Dispatcher,
        jobs: dict[str, Job],
        refs: dict[PageId, PageRef],
        events: EventLog,
        start_ns: int | None,
    ) -> None:
        self._sock = sock
        self._dispatcher = dispatcher
        self._jobs = jobs
        self._refs = refs
        self._events = events
        self._start_ns = start_ns
        self.reported: set[str] = set()

    def now(self) -> int:
        """Trace time; 0 until the clock starts."""
        return 0 if self._start_ns is None else time.monotonic_ns() - self._start_ns

    def start_clock(self) -> None:
        self._start_ns = time.monotonic_ns()

    def wait_for_nodes(
        self, nodes: set[str], timeout_s: float, give_up: bool = True, at_least_ns: int = 0
    ) -> None:
        """Until every node has reported (they warm their models up first)."""
        start = time.monotonic_ns()
        until = start + int(timeout_s * 1e9)
        while self.reported != nodes or time.monotonic_ns() - start < at_least_ns:
            if time.monotonic_ns() > until:
                if give_up:
                    raise TimeoutError(f"nodes never reported: {sorted(nodes - self.reported)}")
                log.warning("nodes not reporting: %s", sorted(nodes - self.reported))
                return
            self._receive(1000)
        log.info("all %d nodes up; starting the trace", len(nodes))

    def run(self, pending: deque[Arrival]) -> None:
        dispatcher, events = self._dispatcher, self._events
        all_down_since: int | None = None
        while not dispatcher.all_ended(self._jobs):
            t = self.now()
            while pending and pending[0].at_ns <= t:
                dispatcher.submit(pending.popleft().job, t)
            for route in dispatcher.step(t):
                job = route.job
                pages = {p.page_id: self._refs[p.page_id] for p in job.pages}
                assign = Assign(job, job.deadline_ns - t, pages)
                self._sock.send_multipart([route.node.encode(), encode(assign)])
            events.write_all(dispatcher.take_events())
            if dispatcher.up:
                all_down_since = None
            elif all_down_since is None:
                all_down_since = t
            elif t - all_down_since > ALL_DOWN_GIVE_UP_NS:
                for job_id in self._jobs:
                    if dispatcher.on_job_end(job_id, t):
                        fields = {"job": job_id, "reason": "no node up"}
                        events.write(Event(Ev.JOB_FAILED, t, fields))
                break
            wait = POLL_MS
            if pending:
                wait = max(0, min(POLL_MS, (pending[0].at_ns - t) // 10**6))
            self._receive(wait)
            events.flush()

    def _receive(self, wait_ms: int) -> None:
        while self._sock.poll(wait_ms):
            wait_ms = 0
            sender, data = self._sock.recv_multipart()
            self._handle(sender, decode(data))

    def _handle(self, sender: bytes, message: Message) -> None:
        t = self.now()
        if isinstance(message, Report):
            self.reported.add(sender.decode())
            self._dispatcher.on_report(message.report, t)
        elif isinstance(message, Ended):
            if self._dispatcher.on_job_end(message.job, t):
                at = t - message.ago_ns
                job = self._jobs[message.job]
                ev = ENDS[message.how]
                fields: dict[str, object] = {"job": message.job, "node": sender.decode()}
                if ev is Ev.JOB_DONE:
                    fields.update(latency_ns=at - job.arrival_ns, on_time=at <= job.deadline_ns)
                self._events.write(Event(ev, at, fields))
                # on disk before the node may forget it: a dispatcher that dies now still
                # knows the job ended when it resumes
                self._events.flush()
            self._sock.send_multipart([sender, encode(Ack(message.job))])

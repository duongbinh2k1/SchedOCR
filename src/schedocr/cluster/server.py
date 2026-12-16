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
from schedocr.cluster.protocol import Assign, Ended, Report, Stop, decode, encode
from schedocr.core.events import Ev, Event
from schedocr.core.ids import PageId
from schedocr.core.jobs import Job
from schedocr.dispatch.dispatcher import DOWN_AFTER_NS, Dispatcher
from schedocr.dispatch.routing import ROUTERS
from schedocr.eventlog import EventLog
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
) -> None:
    arrivals, refs = trace_arrivals(trace, pages_root)
    prepare_out(out, overwrite)
    config = {
        "router": router,
        "nodes": list(nodes),
        "bind": bind,
        "trace": dict(trace.meta),
        **provenance(),
    }
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    ctx = zmq.Context()
    sock = ctx.socket(zmq.ROUTER)
    sock.setsockopt(zmq.LINGER, 1000)
    sock.bind(bind)
    dispatcher = Dispatcher(ROUTERS[router](), nodes, down_after_ns)
    jobs = {str(a.job.job_id): a.job for a in arrivals}
    try:
        _wait_for_nodes(sock, dispatcher, set(nodes), wait_for_nodes_s)
        with EventLog(out / "events.jsonl", out.name) as events:
            _run(sock, dispatcher, deque(arrivals), jobs, refs, events)
        for node in nodes:
            sock.send_multipart([node.encode(), encode(Stop())])
    finally:
        sock.close()
        ctx.term()


def _wait_for_nodes(
    sock: zmq.Socket[bytes], dispatcher: Dispatcher, nodes: set[str], timeout_s: float
) -> None:
    """Start the clock once every node has reported (they warm their models up first)."""
    seen: set[str] = set()
    give_up = time.monotonic() + timeout_s
    while seen != nodes:
        if time.monotonic() > give_up:
            raise TimeoutError(f"nodes never reported: {sorted(nodes - seen)}")
        if sock.poll(1000):
            sender, data = sock.recv_multipart()
            message = decode(data)
            if isinstance(message, Report):
                seen.add(sender.decode())
                dispatcher.on_report(message.report, 0)
    log.info("all %d nodes up; starting the trace", len(nodes))


def _run(
    sock: zmq.Socket[bytes],
    dispatcher: Dispatcher,
    pending: deque[Arrival],
    jobs: dict[str, Job],
    refs: dict[PageId, PageRef],
    events: EventLog,
) -> None:
    start = time.monotonic_ns()
    ended = 0
    all_down_since: int | None = None

    def now() -> int:
        return time.monotonic_ns() - start

    while ended < len(jobs):
        t = now()
        while pending and pending[0].at_ns <= t:
            dispatcher.submit(pending.popleft().job, t)
        for route in dispatcher.step(t):
            job = route.job
            pages = {p.page_id: refs[p.page_id] for p in job.pages}
            assign = Assign(job, job.deadline_ns - t, pages)
            sock.send_multipart([route.node.encode(), encode(assign)])
        events.write_all(dispatcher.take_events())
        if dispatcher.up:
            all_down_since = None
        elif all_down_since is None:
            all_down_since = t
        elif t - all_down_since > ALL_DOWN_GIVE_UP_NS:
            for job_id in jobs:
                if dispatcher.on_job_end(job_id, t):
                    events.write(Event(Ev.JOB_FAILED, t, {"job": job_id, "reason": "no node up"}))
            break
        wait = POLL_MS if not pending else max(0, min(POLL_MS, (pending[0].at_ns - t) // 10**6))
        while sock.poll(wait):
            wait = 0
            sender, data = sock.recv_multipart()
            message = decode(data)
            t = now()
            if isinstance(message, Report):
                dispatcher.on_report(message.report, t)
            elif isinstance(message, Ended) and dispatcher.on_job_end(message.job, t):
                ended += 1
                job = jobs[message.job]
                ev = ENDS[message.how]
                fields: dict[str, object] = {"job": message.job, "node": sender.decode()}
                if ev is Ev.JOB_DONE:
                    fields.update(latency_ns=t - job.arrival_ns, on_time=t <= job.deadline_ns)
                events.write(Event(ev, t, fields))
        events.flush()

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
from schedocr.cluster.protocol import Ack, Assign, Ended, Report, Stop, decode, encode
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
        ended = {e["job"] for e in read_events(out / "events.jsonl") if e["ev"] in ENDS}
        dispatcher.restore_ended(ended)
        start_ns = time.monotonic_ns() - (time.time_ns() - config["clock_start_unix_ns"])
    else:
        prepare_out(out, overwrite)
        config = {
            "router": router,
            "nodes": list(nodes),
            "bind": bind,
            "trace": dict(trace.meta),
            **provenance(),
        }
    ctx = zmq.Context()
    sock = ctx.socket(zmq.ROUTER)
    sock.setsockopt(zmq.LINGER, 1000)
    sock.bind(bind)
    try:
        if resume:
            # the jobs due by now are submitted before the nodes report, so that their
            # reports can claim the ones they hold
            now = time.monotonic_ns() - start_ns
            while pending and pending[0].at_ns <= now:
                dispatcher.submit(pending.popleft().job, now)
            dispatcher.take_events()  # their arrivals are in the log already
        if resume:
            # a node that died meanwhile never reports: go on with the ones that do
            _wait_for_nodes(sock, dispatcher, set(nodes), down_after_ns / 1e9, give_up=False)
        else:
            _wait_for_nodes(sock, dispatcher, set(nodes), wait_for_nodes_s)
        if not resume:
            start_ns = time.monotonic_ns()
            config["clock_start_unix_ns"] = time.time_ns()
            (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
        with EventLog(out / "events.jsonl", out.name) as events:
            _run(sock, dispatcher, pending, jobs, refs, events, start_ns)
        for node in nodes:
            sock.send_multipart([node.encode(), encode(Stop())])
    finally:
        sock.close()
        ctx.term()


def _wait_for_nodes(
    sock: zmq.Socket[bytes],
    dispatcher: Dispatcher,
    nodes: set[str],
    timeout_s: float,
    give_up: bool = True,
) -> None:
    """Start the clock once every node has reported (they warm their models up first)."""
    seen: set[str] = set()
    until = time.monotonic() + timeout_s
    while seen != nodes:
        if time.monotonic() > until:
            if give_up:
                raise TimeoutError(f"nodes never reported: {sorted(nodes - seen)}")
            log.warning("nodes not reporting: %s", sorted(nodes - seen))
            return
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
    start_ns: int,
) -> None:
    all_down_since: int | None = None

    def now() -> int:
        return time.monotonic_ns() - start_ns

    while not dispatcher.all_ended(jobs):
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
            elif isinstance(message, Ended):
                sock.send_multipart([sender, encode(Ack(message.job))])
                if not dispatcher.on_job_end(message.job, t):
                    continue  # ended already, or sent again before our ack arrived
                at = t - message.ago_ns
                job = jobs[message.job]
                ev = ENDS[message.how]
                fields: dict[str, object] = {"job": message.job, "node": sender.decode()}
                if ev is Ev.JOB_DONE:
                    fields.update(latency_ns=at - job.arrival_ns, on_time=at <= job.deadline_ns)
                events.write(Event(ev, at, fields))
        events.flush()

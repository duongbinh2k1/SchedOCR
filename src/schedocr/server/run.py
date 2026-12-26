"""``schedocr serve``: a node behind the HTTP API until SIGINT or SIGTERM.

The port is bound and the node started and warmed up first; then the node loop runs in its
own thread and the HTTP server in the main thread. On a signal the server stops taking jobs,
the node finishes those it has, and everything shuts down (without ``out``, once every
ended job's result was asked for, or after ``result_wait_s``). If the node loop fails (a stall,
no live worker) the server stops and the error is raised.
"""

from __future__ import annotations

import logging
import signal
import socket
import tempfile
import threading
import time
from contextlib import ExitStack, closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from schedocr import __version__, timeouts
from schedocr.core.jobs import DEFAULT_SLO, Slo
from schedocr.core.units import GIB
from schedocr.eventlog import EventLog
from schedocr.node.build import NodeConfig, RunningNode, start_node
from schedocr.node.output import DocumentWriter
from schedocr.node.sinks import LogSink, NodeSink
from schedocr.pages import PageReader
from schedocr.server.app import Answered, make_app
from schedocr.server.http import STOP_SIGNALS, Server
from schedocr.server.intake import Intake
from schedocr.server.jobs import JobStore, QueuedJobs
from schedocr.server.log import NotableEvents, log_access
from schedocr.server.metrics import PrometheusSink
from schedocr.server.spool import KEEP_BYTES, Spool
from schedocr.server.views import PageViews

log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ServeConfig:
    node: NodeConfig
    host: str = "127.0.0.1"
    port: int = 8000
    slo: Slo = DEFAULT_SLO
    spool: Path | None = None  # where to keep the files of jobs (default: the temp dir)
    keep_files_bytes: int = KEEP_BYTES  # of done jobs, to look at their pages
    out: Path | None = None  # also write pages/<job>/*.md and documents.jsonl here
    events: Path | None = None  # also write the event log here
    run_id: str = "serve"
    keep_ended: int = 10_000  # ended jobs kept for their clients (oldest dropped first)
    # without ``out``, results exist only here: after the node drains, HTTP stays up until
    # every ended job's result was asked for, a second signal, or this many seconds
    result_wait_s: float = 60.0


def serve(cfg: ServeConfig) -> None:
    handlers = {s: signal.getsignal(s) for s in STOP_SIGNALS}
    try:
        _serve(cfg)
    finally:
        for s, handler in handlers.items():
            signal.signal(s, handler)


def _serve(cfg: ServeConfig) -> None:
    with ExitStack() as stack:
        # bound first: a port in use fails at once, not after the workers have warmed up
        sock = stack.enter_context(socket.create_server((cfg.host, cfg.port)))
        if cfg.spool is not None:
            cfg.spool.mkdir(parents=True, exist_ok=True)
        # a folder of this run's own, gone with it: the jobs it is for do not outlive it either
        folder = tempfile.TemporaryDirectory(prefix="schedocr-spool-", dir=cfg.spool)
        spool = Spool(Path(stack.enter_context(folder)), cfg.keep_files_bytes)
        views = stack.enter_context(closing(PageViews()))
        reader = stack.enter_context(closing(PageReader()))
        node = stack.enter_context(
            start_node(cfg.node, lambda page: reader.render(spool.source(page)))
        )
        queue = QueuedJobs()
        store = JobStore(cfg.keep_ended, on_drop=spool.drop)
        intake = Intake(spool, queue, store, cfg.slo, reader.describe)
        sinks: list[NodeSink] = []
        if cfg.out is not None:
            sinks.append(stack.enter_context(DocumentWriter(cfg.out, spool.source)))
        if cfg.events is not None:
            sinks.append(LogSink(stack.enter_context(EventLog(cfg.events, cfg.run_id))))
        metrics = PrometheusSink(
            cfg.node.workers,
            cfg.node.budget_bytes,
            cfg.node.device_index,
            models=[str(m) for m in node.catalog.use.values()],
            worker_ids=node.workers,
            assembly_processes=cfg.node.assembly_processes,
            run={
                "run": cfg.run_id,
                "switches": ",".join(f"{k}={v}" for k, v in cfg.node.switches.items()),
                "budget_gib": f"{cfg.node.budget_bytes / GIB:g}",
                "workers": str(cfg.node.workers),
            },
        )
        # the store last: once a client knows that a job has ended, it is written and counted
        sinks += [metrics, NotableEvents(), spool, store]

        epoch = time.monotonic_ns()  # the node's time 0: arrivals are stamped against it
        failure: list[BaseException] = []

        def answered(a: Answered) -> None:
            metrics.on_request(a)
            log_access(a)

        app = make_app(
            intake,
            store,
            spool,
            views.draw,
            clock=lambda: time.monotonic_ns() - epoch,
            ready=lambda: not queue.closed,
            info={**_info(cfg, node), "clock_origin_ns": epoch},
            metrics=metrics.scrape,
            on_request=answered,
        )
        server = Server(app, stop_taking_jobs=queue.close)

        def loop() -> None:
            try:
                node.serve(queue, sinks, start_ns=epoch)
            except BaseException as e:
                failure.append(e)
            finally:
                queue.close()  # if it failed: nobody would do what is accepted from now on
                if not failure and cfg.out is None:
                    _wait_for_claims(store, server, cfg.result_wait_s)
                # HTTP stays up until the node has drained; if it failed, no request still
                # open (an upload that stalls, say) keeps the error from whoever runs us
                server.stop(timeouts.LAST_ANSWERS_S if failure else None)

        thread = threading.Thread(target=loop, name="schedocr-node", daemon=True)
        thread.start()
        log.info("serving on http://%s:%d (open it in a browser)", *sock.getsockname()[:2])
        try:
            server.run(sockets=[sock])
        finally:
            queue.close()  # the node finishes the jobs it has, then its loop returns
            thread.join()  # a signal meanwhile aborts (capture_signals)
        if failure:
            raise failure[0]


def _wait_for_claims(store: JobStore, server: Server, wait_s: float) -> None:
    give_up = time.monotonic() + wait_s
    if left := store.unclaimed():
        log.info("%d results not fetched yet: waiting up to %.0f s (stop again: now)", left, wait_s)
    while store.unclaimed() and not server.should_exit and time.monotonic() < give_up:
        time.sleep(0.2)
    if left := store.unclaimed():
        log.warning("stopping with %d results never asked for", left)


def _info(cfg: ServeConfig, node: RunningNode) -> dict[str, Any]:
    return {
        "version": __version__,
        "workflow": node.catalog.workflow,
        "models": {str(k): str(m) for k, m in node.catalog.use.items()},
        "gpu": node.gpu or node.profiles.gpu,
        "profiled_on": node.profiles.gpu,
        "workers": cfg.node.workers,
        "budget_bytes": node.budget.budget_bytes,
        "outside_allocator_bytes": node.budget.outside_allocator_bytes,
        "allocator_limit_bytes": node.budget.allocator_limit_bytes,
        "profile": str(cfg.node.profile),
        "policies": dict(cfg.node.switches),
        "slo": {"base_s": cfg.slo.base_ns / 1e9, "per_page_s": cfg.slo.per_page_ns / 1e9},
    }

"""``schedocr serve``: a node behind the HTTP API until SIGINT or SIGTERM.

The port is bound and the node started and warmed up first; then the node loop runs in its
own thread and the HTTP server in the main thread. On a signal the server stops taking jobs,
the node finishes those it has, and everything shuts down (without ``out``, once every
ended job's result was asked for, or after ``result_wait_s``). If the node loop fails (a stall,
no live worker) the server stops and the error is raised.
"""

from __future__ import annotations

import logging
import os
import signal
import socket
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import FrameType
from typing import Any

from schedocr import __version__
from schedocr.core.ids import PageId
from schedocr.core.jobs import DEFAULT_SLO, Slo
from schedocr.eventlog import EventLog
from schedocr.node.build import NodeConfig, RunningNode, start_node
from schedocr.node.output import DocumentWriter
from schedocr.node.sinks import LogSink, NodeSink
from schedocr.pages import PageRef, render
from schedocr.server.app import make_app
from schedocr.server.intake import Intake
from schedocr.server.jobs import JobStore, QueuedJobs
from schedocr.server.metrics import PrometheusSink

log = logging.getLogger(__name__)

STOP_SIGNALS = (signal.SIGINT, signal.SIGTERM)


@dataclass(frozen=True, slots=True)
class ServeConfig:
    node: NodeConfig
    host: str = "127.0.0.1"
    port: int = 8000
    slo: Slo = DEFAULT_SLO
    spool: Path | None = None  # uploaded files while their job runs (default: a temp dir)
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
    import uvicorn

    refs: dict[PageId, PageRef] = {}
    with ExitStack() as stack:
        # bound first: a port in use fails at once, not after the workers have warmed up
        sock = stack.enter_context(socket.create_server((cfg.host, cfg.port)))
        spool = cfg.spool or Path(stack.enter_context(tempfile.TemporaryDirectory("-spool")))
        spool.mkdir(parents=True, exist_ok=True)
        node = stack.enter_context(start_node(cfg.node, lambda page: render(refs[page.page_id])))
        queue = QueuedJobs()
        store = JobStore(cfg.keep_ended)
        intake = Intake(spool, refs, queue, store, cfg.slo)
        sinks: list[NodeSink] = [store]
        if cfg.out is not None:
            sinks.append(stack.enter_context(DocumentWriter(cfg.out, refs)))
        if cfg.events is not None:
            sinks.append(LogSink(stack.enter_context(EventLog(cfg.events, cfg.run_id))))
        metrics = PrometheusSink(cfg.node.workers, cfg.node.budget_bytes, cfg.node.device_index)
        sinks.append(metrics)
        sinks.append(intake)  # last: a finished job's files go once every sink is done

        epoch = time.monotonic_ns()  # the node's time 0: arrivals are stamped against it
        serving = threading.Event()
        failure: list[BaseException] = []
        app = make_app(
            intake,
            store,
            clock=lambda: time.monotonic_ns() - epoch,
            ready=lambda: serving.is_set() and not queue.closed and not failure,
            info={**_info(cfg, node), "clock_origin_ns": epoch},
            metrics=metrics.scrape,
        )
        server = _server_class()(uvicorn.Config(app, log_level="warning"), queue.close)

        def loop() -> None:
            serving.set()
            try:
                node.serve(queue, sinks, start_ns=epoch)
            except BaseException as e:
                failure.append(e)
            finally:
                serving.clear()
                if not failure and cfg.out is None:
                    _wait_for_claims(store, server, cfg.result_wait_s)
                server.should_exit = True  # HTTP stays up until the node has drained

        thread = threading.Thread(target=loop, name="schedocr-node", daemon=True)
        thread.start()
        log.info("serving on http://%s:%d", *sock.getsockname()[:2])
        try:
            server.run(sockets=[sock])
        finally:
            queue.close()  # the node finishes the jobs it has, then its loop returns
            thread.join()  # a signal meanwhile aborts (capture_signals)
        if failure:
            raise failure[0]


def _abort(sig: int, frame: FrameType | None) -> None:
    """Exit now, without closing anything: the children exit with this process
    (lifecycle.exit_with_parent); output files may end mid-record."""
    log.warning("aborted (signal %d) while finishing the jobs in flight", sig)
    os._exit(128 + sig)


def _wait_for_claims(store: JobStore, server: Any, wait_s: float) -> None:
    give_up = time.monotonic() + wait_s
    while store.unclaimed() and not server.should_exit and time.monotonic() < give_up:
        time.sleep(0.2)
    if left := store.unclaimed():
        log.warning("stopping with %d results never asked for", left)


def _server_class() -> Any:
    import uvicorn

    class Server(uvicorn.Server):
        """On the first SIGINT or SIGTERM the node stops taking jobs and finishes those it
        has, while the HTTP side keeps answering (status, results); the server exits once
        the node is done. A second signal stops the HTTP side at once; after that, a signal
        aborts (the workers exit with the server)."""

        def __init__(self, config: uvicorn.Config, stop_taking_jobs: Callable[[], None]):
            super().__init__(config)
            self._stop_taking_jobs = stop_taking_jobs
            self._signalled = False

        def handle_exit(self, sig: int, frame: FrameType | None) -> None:
            if self._signalled:
                self.should_exit = True
                return
            self._signalled = True
            log.info("stopping: finishing the jobs in flight")
            self._stop_taking_jobs()

        @contextmanager
        def capture_signals(self) -> Iterator[None]:
            # uvicorn's own re-raises the signal on exit, before the jobs have finished
            for s in STOP_SIGNALS:
                signal.signal(s, self.handle_exit)
            try:
                yield
            finally:
                # until the node has drained, one more signal aborts at once: the default
                # KeyboardInterrupt would close the workers' sockets under the node thread
                for s in STOP_SIGNALS:
                    signal.signal(s, _abort)

    return Server


def _info(cfg: ServeConfig, node: RunningNode) -> dict[str, Any]:
    return {
        "version": __version__,
        "workflow": node.catalog.workflow,
        "models": {str(k): str(m) for k, m in node.catalog.use.items()},
        "gpu": node.profiles.gpu,
        "workers": cfg.node.workers,
        "budget_bytes": node.budget.budget_bytes,
        "outside_allocator_bytes": node.budget.outside_allocator_bytes,
        "allocator_limit_bytes": node.budget.allocator_limit_bytes,
        "profile": str(cfg.node.profile),
        "policies": dict(cfg.node.switches),
        "slo": {"base_s": cfg.slo.base_ns / 1e9, "per_page_s": cfg.slo.per_page_ns / 1e9},
    }

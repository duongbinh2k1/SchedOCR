"""``schedocr serve``: a node behind the HTTP API until SIGINT or SIGTERM.

The node is started and warmed up first; then the node loop runs in its own thread and the
HTTP server in the main thread. On a signal the server stops taking jobs, the node finishes
those it has, and everything shuts down. If the node loop fails (a stall, no live worker)
the server stops and the error is raised.
"""

from __future__ import annotations

import logging
import signal
import tempfile
import threading
import time
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from schedocr import __version__
from schedocr.core.ids import PageId
from schedocr.core.jobs import DEFAULT_SLO, Slo
from schedocr.eventlog import EventLog
from schedocr.node.build import NodeConfig, RunningNode, start_node
from schedocr.node.output import DocumentWriter
from schedocr.node.render import PageRef, render
from schedocr.node.sinks import LogSink, NodeSink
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
    slo: Slo = field(default_factory=lambda: DEFAULT_SLO)
    spool: Path | None = None  # uploaded files while their job runs (default: a temp dir)
    out: Path | None = None  # also write pages/*.md and documents.jsonl here
    events: Path | None = None  # also write the event log here
    run_id: str = "serve"


def serve(cfg: ServeConfig) -> None:
    import uvicorn

    server_class = _server_class()

    refs: dict[PageId, PageRef] = {}
    with ExitStack() as stack:
        spool = cfg.spool or Path(stack.enter_context(tempfile.TemporaryDirectory("-spool")))
        spool.mkdir(parents=True, exist_ok=True)
        node = stack.enter_context(start_node(cfg.node, lambda page: render(refs[page.page_id])))
        queue = QueuedJobs()
        store = JobStore()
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
            ready=lambda: serving.is_set() and not failure,
            info=_info(cfg, node),
            metrics=metrics.scrape,
        )
        server = server_class(
            uvicorn.Config(app, host=cfg.host, port=cfg.port, log_level="warning")
        )

        def loop() -> None:
            serving.set()
            try:
                node.serve(queue, sinks, start_ns=epoch)
            except BaseException as e:
                failure.append(e)
                server.should_exit = True
            finally:
                serving.clear()

        thread = threading.Thread(target=loop, name="schedocr-node", daemon=True)
        thread.start()
        log.info("serving on http://%s:%d", cfg.host, cfg.port)
        server.run()
        queue.close()  # the node finishes the jobs it has, then its loop returns
        log.info("stopping: finishing the jobs in flight")
        thread.join()
        if failure:
            raise failure[0]


def _server_class() -> type:
    import uvicorn

    class Server(uvicorn.Server):
        """Stops on SIGINT or SIGTERM like uvicorn's, without re-raising the signal after:
        the jobs in flight still have to finish (a second signal during that kills)."""

        @contextmanager
        def capture_signals(self) -> Iterator[None]:
            handlers = {s: signal.signal(s, self.handle_exit) for s in STOP_SIGNALS}
            try:
                yield
            finally:
                for s, handler in handlers.items():
                    signal.signal(s, handler)

    return Server


def _info(cfg: ServeConfig, node: RunningNode) -> dict[str, Any]:
    return {
        "version": __version__,
        "workflow": node.catalog.workflow,
        "models": {str(k): str(m) for k, m in node.use.items()},
        "gpu": node.profiles.gpu,
        "workers": cfg.node.workers,
        "budget_bytes": cfg.node.budget_bytes,
        "policies": dict(cfg.node.switches),
        "slo": {"base_s": cfg.slo.base_ns / 1e9, "per_page_s": cfg.slo.per_page_ns / 1e9},
    }

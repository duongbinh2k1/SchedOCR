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
from contextlib import ExitStack, closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import FrameType
from typing import TYPE_CHECKING, Any, TextIO

from schedocr import __version__
from schedocr.core.events import Ev, Event
from schedocr.core.ids import PageId
from schedocr.core.jobs import DEFAULT_SLO, Slo
from schedocr.core.units import GIB
from schedocr.eventlog import EventLog
from schedocr.logs import log_to
from schedocr.node.build import NodeConfig, RunningNode, start_node
from schedocr.node.output import DocumentWriter
from schedocr.node.sinks import LogSink, NodeSink
from schedocr.pages import PageRef, render
from schedocr.server.app import Answered, make_app
from schedocr.server.intake import Intake
from schedocr.server.jobs import JobStore, QueuedJobs
from schedocr.server.metrics import PrometheusSink
from schedocr.server.spool import KEEP_BYTES, Spool
from schedocr.server.views import PageViews
from schedocr.workflow.base import PageDocument, PageOutputs

if TYPE_CHECKING:
    import uvicorn
    from starlette.types import ASGIApp

log = logging.getLogger(__name__)
access_log = logging.getLogger("schedocr.access")

STOP_SIGNALS = (signal.SIGINT, signal.SIGTERM)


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


class NotableEvents:
    """A node sink: the events an operator should see in the server's log (every event is
    in the event log, ``--events``)."""

    def on_event(self, event: Event) -> None:
        f = event.fields
        match event.ev:
            case Ev.JOB_FAILED:
                log.warning("job %s failed: %s", f["job"], f["reason"])
            case Ev.WORKER_DIED:
                log.warning("worker %s died: %s", f["worker"], f["reason"])
            case Ev.WORKER_RESTARTED:
                log.info("worker %s started again", f["worker"])
            case Ev.STALLED:
                log.error("the node made no progress: %s", f["state"])
            case _:
                pass

    def on_page(self, page: PageOutputs, doc: PageDocument) -> None:
        pass


def uvicorn_config(app: ASGIApp) -> uvicorn.Config:
    """uvicorn without its own logging setup (``log_config=None``): its loggers go through
    ``setup_logging``'s, in the same format; warnings and errors only."""
    import uvicorn

    return uvicorn.Config(app, log_level="warning", log_config=None)


def setup_logging(stream: TextIO | None = None) -> None:
    """The server's log, uvicorn's included, to ``stream`` (stderr). Each line: an ISO 8601
    time with its offset (a log shipper takes it as is), level, logger (the access log is
    ``schedocr.access``), message. Worker and assembly processes, and libraries that print,
    write to the same stderr: redirect it to keep everything (07-environment §7.3)."""
    log_to(stream)
    for name in ("uvicorn", "uvicorn.error", "uvicorn.access"):  # as configured elsewhere
        logger = logging.getLogger(name)
        logger.handlers.clear()
        logger.propagate = True


def _observer(metrics: PrometheusSink) -> Callable[[Answered], None]:
    """Each answered request into the metrics, and one line of the access log, except for
    those that come every few seconds, about no job: Prometheus', the readiness probe's, the
    web interface's (``/info``, the job list)."""

    def answered(a: Answered) -> None:
        metrics.on_request(a)
        listing = (a.route, a.method) == ("/jobs", "GET")
        polled = listing or a.route in ("/metrics", "/ready", "/info")
        if not polled or a.status >= 500:
            level = logging.WARNING if a.status >= 500 else logging.INFO
            access_log.log(level, "%s %s %d %.1f ms", a.method, a.path, a.status, a.seconds * 1000)

    return answered


def serve(cfg: ServeConfig) -> None:
    handlers = {s: signal.getsignal(s) for s in STOP_SIGNALS}
    try:
        _serve(cfg)
    finally:
        for s, handler in handlers.items():
            signal.signal(s, handler)


def _serve(cfg: ServeConfig) -> None:
    refs: dict[PageId, PageRef] = {}
    with ExitStack() as stack:
        # bound first: a port in use fails at once, not after the workers have warmed up
        sock = stack.enter_context(socket.create_server((cfg.host, cfg.port)))
        if cfg.spool is not None:
            cfg.spool.mkdir(parents=True, exist_ok=True)
        # a folder of this run's own, gone with it: the jobs it is for do not outlive it either
        folder = tempfile.TemporaryDirectory(prefix="schedocr-spool-", dir=cfg.spool)
        spool = Spool(Path(stack.enter_context(folder)), refs, cfg.keep_files_bytes)
        views = stack.enter_context(closing(PageViews()))
        node = stack.enter_context(start_node(cfg.node, lambda page: render(refs[page.page_id])))
        queue = QueuedJobs()
        store = JobStore(cfg.keep_ended, on_drop=spool.drop)
        intake = Intake(spool, queue, store, cfg.slo)
        sinks: list[NodeSink] = []
        if cfg.out is not None:
            sinks.append(stack.enter_context(DocumentWriter(cfg.out, refs)))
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
        sinks.append(metrics)
        sinks.append(NotableEvents())
        sinks.append(spool)  # after those that use a job's pages: it lets go of them
        # last: once a client is told that a job has ended, it may forget it and take its id
        # again, so every other sink must be done with the job by then
        sinks.append(store)

        epoch = time.monotonic_ns()  # the node's time 0: arrivals are stamped against it
        serving = threading.Event()
        failure: list[BaseException] = []
        app = make_app(
            intake,
            store,
            spool,
            views.draw,
            clock=lambda: time.monotonic_ns() - epoch,
            ready=lambda: serving.is_set() and not queue.closed and not failure,
            info={**_info(cfg, node), "clock_origin_ns": epoch},
            metrics=metrics.scrape,
            on_request=_observer(metrics),
        )
        server = _server_class()(uvicorn_config(app), queue.close)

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
        log.info("serving on http://%s:%d (open it in a browser)", *sock.getsockname()[:2])
        try:
            server.run(sockets=[sock])
        finally:
            queue.close()  # the node finishes the jobs it has, then its loop returns
            thread.join()  # a signal meanwhile aborts (capture_signals)
        if failure:
            raise failure[0]


def _abort(sig: int, frame: FrameType | None) -> None:
    """Exit now, without closing anything: the children exit with this process
    (lifecycle.exit_with_parent); output files may end mid-record. A signal handler: no
    logging (the main thread may be inside a write to stderr), one raw write."""
    os.write(2, f"aborted (signal {sig}) while finishing the jobs in flight\n".encode())
    os._exit(128 + sig)


def _wait_for_claims(store: JobStore, server: Any, wait_s: float) -> None:
    give_up = time.monotonic() + wait_s
    if left := store.unclaimed():
        log.info("%d results not fetched yet: waiting up to %.0f s (stop again: now)", left, wait_s)
    while store.unclaimed() and not server.should_exit and time.monotonic() < give_up:
        time.sleep(0.2)
    if left := store.unclaimed():
        log.warning("stopping with %d results never asked for", left)


def _server_class() -> Any:
    import uvicorn

    class Server(uvicorn.Server):
        """On the first SIGINT or SIGTERM the node stops taking jobs and finishes those it
        has, while the HTTP side keeps answering (status, results); the server exits once
        the node is done. A second signal stops the HTTP side; a third stops it without
        waiting for requests still open; once it has stopped, a signal aborts (the workers
        exit with the server).

        The signal handler only notes the signal: the main thread may be anywhere, inside a
        write to stderr or holding the job queue's lock, so the work (a log line, closing
        the queue) is done on the server's next tick (every 0.1 s), in its event loop."""

        def __init__(self, config: uvicorn.Config, stop_taking_jobs: Callable[[], None]):
            super().__init__(config)
            self._stop_taking_jobs = stop_taking_jobs
            self._signalled = False
            self._draining = False

        def handle_exit(self, sig: int, frame: FrameType | None) -> None:
            if self.should_exit:  # a third: uvicorn stops waiting for open connections
                self.force_exit = True
            elif self._signalled:
                self.should_exit = True
            else:
                self._signalled = True

        async def on_tick(self, counter: int) -> bool:
            if self._signalled and not self._draining:
                self._draining = True
                log.info("stopping: finishing the jobs in flight")
                self._stop_taking_jobs()
            return bool(await super().on_tick(counter))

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

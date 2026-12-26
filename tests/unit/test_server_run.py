"""How the server starts, stops and logs."""

from __future__ import annotations

import asyncio
import io
import logging
import os
import re
import signal
import socket
import threading
import time
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image as PILImage
from starlette.applications import Starlette

from helpers import job
from schedocr import timeouts
from schedocr.core.events import Ev, Event
from schedocr.node.build import NodeConfig
from schedocr.pages import PageRef
from schedocr.processes import ProcessDiedError
from schedocr.server import http, run
from schedocr.server.app import Answered
from schedocr.server.http import Server
from schedocr.server.jobs import QueuedJobs, ShuttingDownError
from schedocr.server.log import NotableEvents, log_access, setup_logging
from schedocr.server.views import PageViews
from server_support import png


def test_a_port_in_use_fails_before_the_node_starts(tmp_path: Path) -> None:
    with socket.create_server(("127.0.0.1", 0)) as taken:
        port = taken.getsockname()[1]
        # the catalog does not even exist: the bind must fail first
        cfg = run.ServeConfig(
            NodeConfig(tmp_path / "none.yaml", tmp_path / "none.yaml", 1), port=port
        )
        with pytest.raises(OSError):
            run.serve(cfg)


class FakeNode:
    """In place of a node: ``serve`` notes its sinks, and may fail."""

    catalog = SimpleNamespace(use={})
    workers = ("w0",)

    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.sinks: list[str] = []

    def serve(self, queue: QueuedJobs, sinks: list[object], start_ns: int) -> None:
        self.sinks = [type(sink).__name__ for sink in sinks]
        if self.error is not None:
            raise self.error


def serve_with(
    node: FakeNode, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, port: int = 0
) -> None:
    monkeypatch.setattr(run, "start_node", lambda cfg, read: nullcontext(node))
    monkeypatch.setattr(run, "_info", lambda cfg, node: {})
    none = tmp_path / "none.yaml"
    out, events = tmp_path / "out", tmp_path / "events.jsonl"
    run.serve(run.ServeConfig(NodeConfig(none, none, 1), port=port, out=out, events=events))


def test_a_job_has_ended_for_clients_only_once_every_other_sink_is_done_with_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Whoever is told that it is done finds its documents written, and it counted."""
    node = FakeNode()
    serve_with(node, tmp_path, monkeypatch)
    assert node.sinks[-1] == "JobStore" and len(node.sinks) == 6


def test_once_the_node_has_failed_no_job_is_accepted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    queues: list[QueuedJobs] = []

    class Queue(QueuedJobs):
        def __init__(self) -> None:
            super().__init__()
            queues.append(self)

    class Http:
        """In place of the HTTP server: until it is told to stop, it takes jobs."""

        stopped = False

        def __init__(self, app: object, stop_taking_jobs: object) -> None: ...

        def stop(self, grace_s: int | None = None) -> None:
            self.stopped = True

        def run(self, sockets: object) -> None:
            give_up = time.monotonic() + 10
            while not self.stopped and time.monotonic() < give_up:
                time.sleep(0.01)
            with pytest.raises(ShuttingDownError):
                queues[0].put(job("late"))

    monkeypatch.setattr(run, "QueuedJobs", Queue)
    monkeypatch.setattr(run, "Server", Http)
    with pytest.raises(RuntimeError, match="no live worker left"):
        serve_with(FakeNode(RuntimeError("no live worker left")), tmp_path, monkeypatch)


def test_a_request_that_never_ends_does_not_hide_that_the_node_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(timeouts, "LAST_ANSWERS_S", 1)
    with socket.create_server(("127.0.0.1", 0)) as free:
        port = free.getsockname()[1]
    uploading = threading.Event()

    class Fails(FakeNode):
        def serve(self, queue: QueuedJobs, sinks: list[object], start_ns: int) -> None:
            assert uploading.wait(20)
            time.sleep(0.3)  # the request is in the server's hands
            raise RuntimeError("no live worker left")

    def upload() -> None:  # and stall
        client.connect(("127.0.0.1", port))
        client.sendall(
            b"POST /jobs HTTP/1.1\r\nHost: x\r\nContent-Length: 1000\r\n"
            b"Content-Type: multipart/form-data; boundary=b\r\n\r\n--b\r\n"
        )
        uploading.set()

    with socket.socket() as client:
        threading.Timer(1.0, upload).start()
        started = time.monotonic()
        with pytest.raises(RuntimeError, match="no live worker"):
            serve_with(Fails(), tmp_path, monkeypatch, port=port)
        assert uploading.is_set() and time.monotonic() - started < 15


def test_a_stop_signal_is_only_noted_in_the_handler_and_acted_on_at_the_next_tick() -> None:
    # the handler runs wherever the main thread was: inside a write to stderr, or holding
    # the job queue's lock; logging or closing the queue there can fail or deadlock
    closed: list[bool] = []
    server = Server(Starlette(), lambda: closed.append(True))
    server.handle_exit(signal.SIGINT, None)
    assert not closed and not server.should_exit
    asyncio.run(server.on_tick(0))
    assert closed == [True] and not server.should_exit  # draining: HTTP stays up
    asyncio.run(server.on_tick(1))
    assert closed == [True]  # once
    server.handle_exit(signal.SIGINT, None)
    assert server.should_exit and not server.force_exit  # a second stops the HTTP side
    server.handle_exit(signal.SIGINT, None)
    assert server.force_exit  # a third: no waiting for open connections


def test_after_uvicorn_stops_one_more_signal_aborts() -> None:
    server = Server(Starlette(), lambda: None)
    before = signal.getsignal(signal.SIGINT)
    try:
        with server.capture_signals():
            assert signal.getsignal(signal.SIGINT) == server.handle_exit
        assert signal.getsignal(signal.SIGINT) is http._abort
        assert signal.getsignal(signal.SIGTERM) is http._abort
    finally:
        for s in http.STOP_SIGNALS:
            signal.signal(s, before)


def test_the_server_log_has_an_iso_time_level_and_logger() -> None:
    root = logging.getLogger()
    before = (root.handlers[:], root.level)
    out = io.StringIO()
    try:
        setup_logging(out)
        logging.getLogger("schedocr.access").info("GET /jobs 200 1.0 ms")
        logging.getLogger("uvicorn.error").warning("Exception in ASGI application")
    finally:
        root.handlers, root.level = before[0], before[1]
    lines = out.getvalue().splitlines()
    assert [line.split(" ", 1)[1] for line in lines] == [
        "INFO schedocr.access GET /jobs 200 1.0 ms",
        "WARNING uvicorn.error Exception in ASGI application",  # uvicorn's too, same format
    ]
    when = lines[0].split(" ", 1)[0]
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}[+-]\d\d:\d\d", when)
    assert abs(datetime.fromisoformat(when).timestamp() - datetime.now().timestamp()) < 60


def test_uvicorn_logs_through_the_server_s_logging() -> None:
    config = Server(Starlette(), lambda: None).config
    assert config.log_config is None  # no handlers of its own, in another format
    config.configure_logging()
    assert logging.getLogger("uvicorn.error").level == logging.WARNING


def test_the_access_log_leaves_out_what_is_only_polled(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level("INFO", logger="schedocr.access"):
        for route in ("/metrics", "/ready", "/info", "/jobs"):
            log_access(Answered(route, "GET", route, 200, 0.002))
        log_access(Answered("/jobs", "POST", "/jobs", 202, 0.002))
        log_access(Answered("/jobs", "GET", "/jobs?last=9", 500, 0.002))
    assert [r.getMessage() for r in caplog.records] == [
        "POST /jobs 202 2.0 ms",
        "GET /jobs?last=9 500 2.0 ms",
    ]


def test_the_server_log_tells_failures_and_server_errors(caplog: pytest.LogCaptureFixture) -> None:
    notable = NotableEvents()
    with caplog.at_level("INFO"):
        notable.on_event(Event(Ev.JOB_FAILED, 0, {"job": "j1", "reason": "out of memory"}))
        notable.on_event(Event(Ev.WORKER_DIED, 0, {"worker": "w0", "reason": "exit 1"}))
        notable.on_event(Event(Ev.PAGE_DONE, 0, {"page": "j2-p0", "job": "j2"}))  # not told
        log_access(Answered("/jobs", "POST", "/jobs", 500, 0.1))
    assert [(r.levelname, r.getMessage()) for r in caplog.records] == [
        ("WARNING", "job j1 failed: out of memory"),
        ("WARNING", "worker w0 died: exit 1"),
        ("WARNING", "POST /jobs 500 100.0 ms"),
    ]


def test_page_views_are_drawn_in_another_process(tmp_path: Path) -> None:
    (tmp_path / "a.png").write_bytes(png())
    page = PageRef(tmp_path / "a.png")

    async def look() -> None:
        views = PageViews()
        assert views._processes.children() == []  # a server nobody looks at has none
        try:
            data = await views.draw(page, 15)
            assert PILImage.open(io.BytesIO(data)).size == (15, 10)
            assert os.getpid() not in {p.pid for p in views._processes.children()}
            with pytest.raises(ValueError, match="cannot read"):  # the page's own fault
                await views.draw(PageRef(tmp_path / "none.png"), 15)
        finally:
            views.close()

    async def look_at_one_that_takes_forever() -> None:
        os.mkfifo(tmp_path / "b.png")  # nobody writes to it: reading it never ends
        page = PageRef(tmp_path / "b.png")
        views = PageViews(timeout_s=0.5)
        try:
            with pytest.raises(ProcessDiedError):
                await views.draw(page, 15)
        finally:
            views.close()

    asyncio.run(look())
    asyncio.run(look_at_one_that_takes_forever())

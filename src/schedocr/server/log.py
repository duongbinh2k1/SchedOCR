"""The server's log: its format, the node events worth a line, and the access log."""

from __future__ import annotations

import logging
from typing import TextIO

from schedocr.core.events import Ev, Event
from schedocr.logs import log_to
from schedocr.server.app import Answered
from schedocr.workflow.base import PageDocument, PageOutputs

log = logging.getLogger("schedocr.server")
access_log = logging.getLogger("schedocr.access")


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


def log_access(a: Answered) -> None:
    """One line of the access log for an answered request, except for those that come every
    few seconds, about no job: Prometheus', the readiness probe's, the web interface's
    (``/info``, the job list)."""
    listing = (a.route, a.method) == ("/jobs", "GET")
    polled = listing or a.route in ("/metrics", "/ready", "/info")
    if not polled or a.status >= 500:
        level = logging.WARNING if a.status >= 500 else logging.INFO
        access_log.log(level, "%s %s %d %.1f ms", a.method, a.path, a.status, a.seconds * 1000)

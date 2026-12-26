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
    """Log to ``stream`` (stderr), uvicorn included. Other processes and libraries write to the
    same stderr, so redirect it to keep everything (07-environment §7.3)."""
    log_to(stream)
    for name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        logger = logging.getLogger(name)
        logger.handlers.clear()
        logger.propagate = True


class NotableEvents:
    """A node sink that logs the events an operator should see; ``--events`` keeps them all."""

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
    """One access log line per request; those polled every few seconds only on a 5xx."""
    listing = (a.route, a.method) == ("/jobs", "GET")
    polled = listing or a.route in ("/metrics", "/ready", "/info")
    if not polled or a.status >= 500:
        level = logging.WARNING if a.status >= 500 else logging.INFO
        access_log.log(level, "%s %s %d %.1f ms", a.method, a.path, a.status, a.seconds * 1000)

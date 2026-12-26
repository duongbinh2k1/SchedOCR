"""Where a node's outcomes go: every event, and every finished page with its document.

A sink must be quick: it runs on the node loop, between GPU commands."""

from __future__ import annotations

from typing import Protocol

from schedocr.core.events import Ev, Event
from schedocr.eventlog import EventLog
from schedocr.workflow.base import PageDocument, PageOutputs


class NodeSink(Protocol):
    def on_event(self, event: Event) -> None: ...

    def on_page(self, page: PageOutputs, doc: PageDocument) -> None:
        """A page is done; called before its job's ``job_done`` event."""
        ...


class Failures:
    """The jobs that failed, and why."""

    def __init__(self) -> None:
        self.reasons: dict[str, str] = {}

    def on_event(self, event: Event) -> None:
        if event.ev is Ev.JOB_FAILED:
            self.reasons[str(event.fields["job"])] = str(event.fields["reason"])

    def on_page(self, page: PageOutputs, doc: PageDocument) -> None:
        pass


class LogSink:
    """Every event into the run's event log."""

    def __init__(self, log: EventLog) -> None:
        self._log = log

    def on_event(self, event: Event) -> None:
        self._log.write(event)

    def on_page(self, page: PageOutputs, doc: PageDocument) -> None:
        pass

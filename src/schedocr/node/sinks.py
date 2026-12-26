"""Where a node's events and finished pages go. A sink must be quick: it runs on the node loop."""

from __future__ import annotations

from typing import Protocol

from schedocr.core.events import Ev, Event
from schedocr.eventlog import EventLog
from schedocr.workflow.base import PageDocument, PageOutputs


class NodeSink(Protocol):
    def on_event(self, event: Event) -> None: ...

    def on_page(self, page: PageOutputs, doc: PageDocument) -> None:
        """Called before the job's ``job_done`` event."""
        ...


class Failures:
    def __init__(self) -> None:
        self.reasons: dict[str, str] = {}

    def on_event(self, event: Event) -> None:
        if event.ev is Ev.JOB_FAILED:
            self.reasons[str(event.fields["job"])] = str(event.fields["reason"])

    def on_page(self, page: PageOutputs, doc: PageDocument) -> None:
        pass


class LogSink:
    def __init__(self, log: EventLog) -> None:
        self._log = log

    def on_event(self, event: Event) -> None:
        self._log.write(event)

    def on_page(self, page: PageOutputs, doc: PageDocument) -> None:
        pass

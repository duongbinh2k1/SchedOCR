"""One log format for every process of a node (07-environment §7.3)."""

from __future__ import annotations

import logging
from datetime import datetime
from typing import TextIO

FORMAT = "%(asctime)s %(levelname)s %(name)s %(message)s"


class IsoTimeFormatter(logging.Formatter):
    def formatTime(self, record: logging.LogRecord, datefmt: str | None = None) -> str:  # noqa: N802
        when = datetime.fromtimestamp(record.created).astimezone()
        return when.isoformat(timespec="milliseconds")


def log_to(stream: TextIO | None = None) -> None:
    """Send every logger of this process to ``stream`` (default: stderr)."""
    handler = logging.StreamHandler(stream)
    handler.setFormatter(IsoTimeFormatter(FORMAT))
    logging.basicConfig(level=logging.INFO, handlers=[handler], force=True)

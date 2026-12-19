"""One log format for every process of a node: the server, its workers and its assembly
processes all write to the same stderr (07-environment §7.3)."""

from __future__ import annotations

import logging
from datetime import datetime
from typing import TextIO

FORMAT = "%(asctime)s %(levelname)s %(name)s %(message)s"


class IsoTimeFormatter(logging.Formatter):
    """Times in ISO 8601 with their offset, which a log shipper takes as is."""

    def formatTime(self, record: logging.LogRecord, datefmt: str | None = None) -> str:  # noqa: N802
        when = datetime.fromtimestamp(record.created).astimezone()
        return when.isoformat(timespec="milliseconds")


def log_to(stream: TextIO | None = None) -> None:
    """Every logger of this process to ``stream`` (stderr): ISO time, level, logger, message."""
    handler = logging.StreamHandler(stream)
    handler.setFormatter(IsoTimeFormatter(FORMAT))
    logging.basicConfig(level=logging.INFO, handlers=[handler], force=True)

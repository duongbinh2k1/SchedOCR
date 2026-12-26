"""The JSONL event log: one line per event, the source of truth for every metric."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from types import TracebackType
from typing import IO, Any

from schedocr.core.events import Ev, Event


class EventLog:
    """Writes one run's events to ``path``, replacing the file. Use as a context manager."""

    def __init__(self, path: Path, run_id: str) -> None:
        self.path = path
        self.run_id = run_id
        self._file: IO[str] | None = None

    def __enter__(self) -> EventLog:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # line-buffered: a log shipper sees each event at once, and a crash loses none written
        self._file = self.path.open("w", encoding="utf-8", buffering=1)
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def write(self, event: Event) -> None:
        if self._file is None:
            raise RuntimeError("event log is not open")
        self._file.write(json.dumps(event.record(self.run_id), default=_encode) + "\n")

    def close(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None


def read_events(path: Path, *kinds: Ev) -> Iterator[dict[str, Any]]:
    """Records of ``path`` in order, only of ``kinds`` if given, without a last line cut short."""
    wanted = {str(k) for k in kinds}
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.endswith("\n"):
                return  # the last line: the writer was killed mid-write
            if not line.strip():
                continue
            record: dict[str, Any] = json.loads(line)
            if not wanted or record["ev"] in wanted:
                yield record


def _encode(value: object) -> object:
    if isinstance(value, (set, frozenset, tuple)):
        return sorted(value, key=str) if isinstance(value, (set, frozenset)) else list(value)
    return str(value)


def truncated(path: Path) -> bool:
    """Whether the log's last line was cut short."""
    with path.open("rb") as f:
        f.seek(0, 2)
        if f.tell() == 0:
            return False
        f.seek(-1, 2)
        return f.read(1) != b"\n"

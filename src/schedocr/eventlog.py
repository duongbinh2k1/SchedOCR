"""The JSONL event log: one line per event, the source of truth for every metric."""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from pathlib import Path
from types import TracebackType
from typing import IO, Any

from schedocr.core.events import Ev, Event


class EventLog:
    """Appends events of one run to ``path``; use as a context manager."""

    def __init__(self, path: Path, run_id: str) -> None:
        self.path = path
        self.run_id = run_id
        self._file: IO[str] | None = None

    def __enter__(self) -> EventLog:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = self.path.open("a", encoding="utf-8")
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

    def write_all(self, events: Iterable[Event]) -> None:
        for e in events:
            self.write(e)

    def flush(self) -> None:
        if self._file is not None:
            self._file.flush()

    def close(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None


def read_events(path: Path, *kinds: Ev) -> Iterator[dict[str, Any]]:
    """Records of ``path`` in order, only those of ``kinds`` if any are given."""
    wanted = {str(k) for k in kinds}
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            record: dict[str, Any] = json.loads(line)
            if not wanted or record["ev"] in wanted:
                yield record


def _encode(value: object) -> object:
    if isinstance(value, (set, frozenset, tuple)):
        return sorted(value, key=str) if isinstance(value, (set, frozenset)) else list(value)
    return str(value)

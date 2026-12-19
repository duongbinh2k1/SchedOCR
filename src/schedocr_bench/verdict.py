"""Whether a run is reported (04-experiments §4.1): it ended, its memory check passed, and
its client offered the trace's load. ``verdict.json`` records the answer when a run ends;
``report`` leaves out the runs that fail and names them."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

from schedocr.core.events import Ev
from schedocr.eventlog import read_events, truncated
from schedocr_bench.client import CLIENT_FILE
from schedocr_bench.memory_check import MEMORY_FILE

VERDICT_FILE = "verdict.json"


def problems(run: Path) -> list[str]:
    """Why the run is not reported; empty if it is. Problems recorded when the run ended
    (e.g. the server's exit) come first; the rest are read from the run's files."""
    recorded = (_json(run / VERDICT_FILE) or {}).get("recorded", [])
    found = list(recorded)
    events = run / "events.jsonl"
    if not events.exists() or not any(True for _ in read_events(events, Ev.RUN_END)):
        found.append("the run did not end")
    elif truncated(events):
        found.append("the event log is cut short")
    config = _json(run / "config.json") or {}
    watched = config.get("watch_memory", True)
    memory = _json(run / MEMORY_FILE)
    if watched and memory is None:
        found.append("no memory check")
    elif memory is not None and not memory["ok"]:
        found.append("failed the memory check (memory.json)")
    client = _json(run / CLIENT_FILE)
    if client is None:
        found.append("no client report")
    elif not client["ok"]:
        if "arrival_lag_p95_ms" in client:
            lag = (
                f"arrival lag p95 {client['arrival_lag_p95_ms']:.0f} ms, "
                f"max {client['arrival_lag_max_ms']:.0f} ms"
            )
        else:  # a run made before D-25 recorded its p99
            lag = f"arrival lag p99 {client.get('arrival_lag_p99_ms', float('nan')):.0f} ms"
        found.append(
            f"the client did not offer the trace's load: {client['accepted']} of "
            f"{client['jobs']} jobs accepted, {lag}"
        )
    return found


def write_verdict(run: Path, more: Sequence[str] = ()) -> list[str]:
    """``more``: problems only known while the run went (they are kept in the verdict)."""
    (run / VERDICT_FILE).unlink(missing_ok=True)
    found = [*more, *problems(run)]
    verdict = {"ok": not found, "problems": found, "recorded": list(more)}
    (run / VERDICT_FILE).write_text(json.dumps(verdict, indent=2), encoding="utf-8")
    return found


def _json(path: Path) -> dict | None:  # type: ignore[type-arg]
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

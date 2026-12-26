"""Events and result directories of made-up runs, for the bench's tests."""

from __future__ import annotations

import json
from pathlib import Path

S = 1_000_000_000


def arrived(job: str, pages: int, at: float) -> dict[str, object]:
    return {"ev": "job_arrived", "ts_ns": int(at * S), "job": job, "pages": pages,
            "arrival_ns": int(at * S)}  # fmt: skip


def done(job: str, at: float, latency: float, on_time: bool) -> dict[str, object]:
    return {"ev": "job_done", "ts_ns": int(at * S), "job": job,
            "latency_ns": int(latency * S), "on_time": on_time}  # fmt: skip


def finished_run(run: Path, *events: dict[str, object], **config: object) -> Path:
    """A run that passes every check, with these events."""
    run.mkdir(parents=True)
    ended = {"ev": "run_end", "ts_ns": 1, "run_id": "r"}
    (run / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in [*events, ended]))
    (run / "config.json").write_text(json.dumps({"watch_memory": False, **config}))
    (run / "client.json").write_text('{"ok": true}')
    (run / "verdict.json").write_text('{"ok": true, "problems": [], "recorded": []}')
    return run

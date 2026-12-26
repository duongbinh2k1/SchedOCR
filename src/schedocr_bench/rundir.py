"""The result directory of a run: its files, and what several modules read from them."""

from __future__ import annotations

import json
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

CONFIG = "config.json"  # the resolved configuration and the provenance
PROFILE = "profile.yaml"  # a copy of the profile used
EVENTS = "events.jsonl"  # every decision and outcome, written by the server
DOCUMENTS = "documents.jsonl"  # the parsed pages, written by the server
PAGES = "pages"  # their Markdown: pages/<job>/<page>.md
SERVER_LOG = "server.log"
CLIENT_LOG = "client.jsonl"  # every send
CLIENT = "client.json"  # their summary
MEMORY = "memory.json"  # the memory check
CPU = "cpu.json"  # the check of other programs
SMI_BEFORE = "nvidia-smi.before.txt"
SMI_AFTER = "nvidia-smi.after.txt"
VERDICT = "verdict.json"  # whether the run is reported
METRICS = "metrics.json"  # written by ``report``
FILES = (
    CONFIG, PROFILE, EVENTS, DOCUMENTS, SERVER_LOG, CLIENT_LOG, CLIENT, MEMORY, CPU, SMI_BEFORE,
    SMI_AFTER, VERDICT, METRICS,
)  # fmt: skip


def prepare(out: Path, overwrite: bool) -> None:
    """Make ``out``; if it holds a run, refuse, or with ``overwrite`` clear all of that run."""
    existing = [out / name for name in FILES if (out / name).exists()]
    if existing and not overwrite:
        raise FileExistsError(f"{out} already holds a run; choose another directory or overwrite")
    for path in existing:
        path.unlink()
    shutil.rmtree(out / PAGES, ignore_errors=True)
    out.mkdir(parents=True, exist_ok=True)


def read(run: Path, name: str) -> dict[str, Any]:
    """A JSON file of the run; empty if it is missing or cut short."""
    try:
        return dict(json.loads((run / name).read_text(encoding="utf-8")))
    except (FileNotFoundError, ValueError):
        return {}


def write(run: Path, name: str, value: Mapping[str, Any]) -> None:
    (run / name).write_text(json.dumps(value, indent=2), encoding="utf-8")


def record(run: Path, more: Mapping[str, Any]) -> None:
    """Add to the run's configuration."""
    write(run, CONFIG, {**read(run, CONFIG), **more})


def replayed(argv: Sequence[str]) -> list[str]:
    """The trace and options in a replay's command line, without ``--out`` and ``--port``; empty if
    it is no replay."""
    if "replay" not in argv:
        return []
    args = list(argv[argv.index("replay") + 1 :])
    for option in ("--out", "--port"):
        while option in args:
            at = args.index(option)
            del args[at : at + 2]
    return args


def trace_of(config: Mapping[str, Any]) -> str | None:
    args = replayed(config.get("argv", []))
    return args[0] if args else None

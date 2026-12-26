"""Whether a run is reported (04-experiments §4.1): it ended, kept to its memory, was offered the
trace's load, and had the machine to itself."""

from __future__ import annotations

from collections.abc import Sequence
from enum import StrEnum
from pathlib import Path

from schedocr.core.events import Ev
from schedocr.eventlog import read_events, truncated
from schedocr_bench import rundir


class Outcome(StrEnum):
    REPORTED = "reported"
    # ``attempt`` makes these two again, as they say nothing about the system
    CRASHED = "crashed"  # it broke off, or left no verdict
    DISTURBED = "disturbed"  # other programs used the CPU
    UNREPORTED = "unreported"


def problems(run: Path) -> list[str]:
    """Why the run is not reported; empty if it is. Problems recorded when it ended come first."""
    verdict = rundir.read(run, rundir.VERDICT)
    if not verdict:
        return ["it broke off: it left no verdict"]
    return [*verdict["recorded"], *_checks(run)]


def _checks(run: Path) -> list[str]:
    found = []
    events = run / rundir.EVENTS
    if not events.exists() or not any(True for _ in read_events(events, Ev.RUN_END)):
        found.append("the run did not end")
    elif truncated(events):
        found.append("the event log is cut short")
    memory = rundir.read(run, rundir.MEMORY)
    if not memory and rundir.read(run, rundir.CONFIG).get("watch_memory", True):
        found.append("no memory check")
    elif memory and not memory["ok"]:
        found.append("failed the memory check (memory.json)")
    client = rundir.read(run, rundir.CLIENT)
    if not client:
        found.append("no client report")
    elif not client["ok"]:
        found.append(
            f"the client did not offer the trace's load: {client['accepted']} of "
            f"{client['jobs']} jobs accepted, arrival lag p95 "
            f"{client['arrival_lag_p95_ms']:.0f} ms, max {client['arrival_lag_max_ms']:.0f} ms"
        )
    if _disturbed(run):
        found.append("disturbed by other programs, or not watched to the end (cpu.json)")
    return found


def _disturbed(run: Path) -> bool:
    """The runs made before this check was there have no cpu.json (E0-E3, 212e48b)."""
    return (run / rundir.CPU).exists() and not rundir.read(run, rundir.CPU).get("ok")


def write_verdict(run: Path, more: Sequence[str] = (), broke_off: bool = False) -> list[str]:
    """``more``: problems known only during the run; the verdict keeps them."""
    found = [*more, *_checks(run)]
    verdict = {"ok": not found, "problems": found, "recorded": list(more), "broke_off": broke_off}
    rundir.write(run, rundir.VERDICT, verdict)
    return found


def outcome(run: Path) -> Outcome:
    verdict = rundir.read(run, rundir.VERDICT)
    if not verdict or verdict.get("broke_off"):
        return Outcome.CRASHED
    if verdict["ok"]:
        return Outcome.REPORTED
    return Outcome.DISTURBED if _disturbed(run) else Outcome.UNREPORTED

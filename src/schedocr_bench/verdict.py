"""Whether a run is reported (04-experiments §4.1): it ended, it kept to its memory, its
client offered the trace's load, and other programs left the machine to it. ``verdict.json``
records the answer when a run ends; ``report`` leaves out the runs that fail and names them.
"""

from __future__ import annotations

from collections.abc import Sequence
from enum import StrEnum
from pathlib import Path

from schedocr.core.events import Ev
from schedocr.eventlog import read_events, truncated
from schedocr_bench import rundir


class Outcome(StrEnum):
    REPORTED = "reported"
    # these two say nothing about the system measured: ``attempt`` runs the trace again
    CRASHED = "crashed"  # it broke off, or left no verdict
    DISTURBED = "disturbed"  # other programs used the CPU
    UNREPORTED = "unreported"


def problems(run: Path) -> list[str]:
    """Why the run is not reported; empty if it is. Problems recorded when the run ended
    (e.g. the server's exit) come first; the rest are read from the run's files."""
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
    """The runs made before this check was there have no cpu.json (E0-E3, 3aa96b9)."""
    return (run / rundir.CPU).exists() and not rundir.read(run, rundir.CPU).get("ok")


def write_verdict(run: Path, more: Sequence[str] = (), broke_off: bool = False) -> list[str]:
    """``more``: problems only known while the run went (they are kept in the verdict)."""
    found = [*more, *_checks(run)]
    verdict = {"ok": not found, "problems": found, "recorded": list(more), "broke_off": broke_off}
    rundir.write(run, rundir.VERDICT, verdict)
    return found


def outcome(run: Path) -> Outcome:
    """How a run that has started turned out."""
    verdict = rundir.read(run, rundir.VERDICT)
    if not verdict or verdict.get("broke_off"):
        return Outcome.CRASHED
    if verdict["ok"]:
        return Outcome.REPORTED
    return Outcome.DISTURBED if _disturbed(run) else Outcome.UNREPORTED

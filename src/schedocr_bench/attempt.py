"""One run of an experiment (``schedocr-bench attempt``, 04-experiments §4.7): made once, and made
again if it crashed or was disturbed.

A replay is a process of its own that logs to ``<run>.log``, beside the result directory. A run
that is replaced moves, with its log, to ``<experiment>/.<why>/<run>.<time>``.
"""

from __future__ import annotations

import fcntl
import os
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from enum import StrEnum
from pathlib import Path

from schedocr_bench import rundir
from schedocr_bench.metrics import run_metrics
from schedocr_bench.provenance import provenance, same_code
from schedocr_bench.verdict import Outcome, outcome

TRIES = 3
BENCH = (sys.executable, "-m", "schedocr_bench.cli")
INTERRUPTED = 130  # the exit status of a bench stopped by Ctrl-C
STALE = "stale"  # made by other code or another command
UNCOMMITTED = "uncommitted changes to the code: commit them, so each run names its code"
LOCK = Path(tempfile.gettempdir()) / f"schedocr-bench-{os.getuid()}.lock"  # for all checkouts


class Rerun(StrEnum):
    UNREPORTED = "unreported"
    STALE = "stale"


class StopError(RuntimeError):
    """The experiment cannot go on; the message says what to do."""


@contextmanager
def one_at_a_time(say: Callable[[str], None], path: Path = LOCK) -> Iterator[None]:
    """Wait until no other ``attempt`` is running, as a run needs the machine to itself."""
    with path.open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            say("waiting for another run to end")
            fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def attempt(
    out: Path,
    replay: Sequence[str],
    *,
    wait_until_quiet: Callable[[], None],
    say: Callable[[str], None],
    port: int = 0,
    rerun: Sequence[Rerun] = (),
    dry: bool = False,
    must_pass: bool = False,
    tries: int = TRIES,
    bench: Sequence[str] = BENCH,
) -> None:
    """Return once ``out`` holds a finished run. ``replay`` is a trace and the options of
    ``schedocr-bench replay``, without ``--out`` and ``--port``. With ``must_pass``, StopError
    unless the run is reported and no job failed."""
    command = [*bench, "replay", *replay, "--out", str(out), *(["--port", str(port)] * bool(port))]
    found: str | None = outcome(out) if out.exists() else None
    # a crashed run is made again, whatever made it
    if found not in (None, Outcome.CRASHED) and (other := _made_by_other(out, replay)):
        found = STALE
    done = found in (Outcome.REPORTED, Outcome.UNREPORTED) and found not in rerun
    stop = None
    if found == STALE and STALE not in rerun:
        stop = (
            f"{out} was made by {other}. RERUN=stale makes it again; to go on with an "
            "experiment while the code changes, run it from a checkout of its own (git worktree)"
        )
    elif not done and _uncommitted():
        stop = UNCOMMITTED
    if dry:
        say(f"{out}: done already ({found})" if done else stop or " ".join(command))
        return
    if stop:
        raise StopError(stop)
    if done:
        say(f"{out}: done already ({found})")
        _check(out, must_pass)
        return
    if found is not None:
        _aside(out, found)
    for n in range(1, tries + 1):
        say(f"{out}: waiting until the machine is quiet")
        wait_until_quiet()
        if _uncommitted():  # edited while it waited
            raise StopError(UNCOMMITTED)
        say(f"{out}: running" + (f" (try {n} of {tries})" if n > 1 else ""))
        _run(command, _log(out))
        turned_out, said = outcome(out), _said(out)
        if turned_out not in (Outcome.CRASHED, Outcome.DISTURBED):
            say(f"{out}: {turned_out}: {said}")
            _check(out, must_pass)
            return
        kept = _aside(out, turned_out)
        say(f"{out}: {turned_out}: {said} (kept as {kept})")
    raise StopError(
        f"{out}: {turned_out} at every one of {tries} tries; end the cause, then start again"
    )


def _uncommitted() -> bool:
    return provenance()["dirty"] is not False


def _made_by_other(out: Path, replay: Sequence[str]) -> str | None:
    """What made the run in ``out``; None if ``replay`` on the current code would make the same."""
    config = rundir.read(out, rundir.CONFIG)
    if "argv" not in config:
        return "a command it has no record of"
    if (made_by := rundir.replayed(config["argv"])) != list(replay):
        return f"another command: replay {' '.join(made_by)}"
    if config["dirty"] is not False:
        return "code that was not committed"
    return None if same_code(config["commit"]) else f"other code: {config['commit']}"


def _run(command: Sequence[str], log: Path) -> None:
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("wb") as f:
        bench = subprocess.Popen(command, stdout=f, stderr=subprocess.STDOUT)
        try:
            status = bench.wait()
        except KeyboardInterrupt:  # the bench got it too and stops its server
            bench.wait()
            raise
    if status == INTERRUPTED:  # the signal reached the bench alone
        raise KeyboardInterrupt


def _check(out: Path, must_pass: bool) -> None:
    if must_pass and (outcome(out) != Outcome.REPORTED or run_metrics(out).jobs_failed):
        raise StopError(f"{out} did not pass: {_said(out)}")


def _said(out: Path) -> str:
    """Why the run is not reported, or the last line it printed."""
    if problems := rundir.read(out, rundir.VERDICT).get("problems"):
        return str(problems[0])
    last = _log(out).read_text(encoding="utf-8", errors="replace").strip().splitlines()[-1:]
    return last[0] if last else "no word"


def _log(out: Path) -> Path:
    return out.with_name(f"{out.name}.log")


def _aside(out: Path, why: str) -> Path:
    kept = out.parent / f".{why}" / f"{out.name}.{time.strftime('%Y%m%dT%H%M%S')}"
    while kept.exists():
        kept = kept.with_name(f"{kept.name}+")
    kept.parent.mkdir(exist_ok=True)
    out.mkdir(exist_ok=True)  # the replay may have failed before making it
    out.rename(kept)
    if (log := _log(out)).exists():
        log.rename(kept / "run.log")
    return kept

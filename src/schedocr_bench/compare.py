"""Two systems on the same traces (``schedocr-bench compare``, D-27): the jobs that only one of
them finished on time."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from schedocr.core.events import Ev
from schedocr.eventlog import read_events
from schedocr_bench.rundir import CONFIG, EVENTS, read
from schedocr_bench.verdict import problems

# keys of config.json that must be equal within a pair
OF_A_PAIR = {
    "trace": "the runs of a pair must replay one trace",
    "commit": "the runs of a pair must be of one commit",
    "catalog": "the runs of a pair must use one catalog",
    "profile": "the runs of a pair must use one profile",
    "assembly_processes": "the runs of a pair must have as many assembly processes",
}


def unlike(configs: Sequence[Mapping[str, Any]]) -> str | None:
    """Why runs A B [A B ...] with these config.json cannot be compared; None if they can."""
    first, second = configs[0], configs[1]
    for side in (configs[::2], configs[1::2]):
        if any(c["switches"] != side[0]["switches"] for c in side):
            return "each side of the pairs must be one system"
    if first["switches"] == second["switches"]:
        return "both sides are the same system"
    if any(c[k] != first[k] for c in configs for k in ("budget_bytes", "workers")):
        return "runs of different budgets or workers"
    if any(c["dirty"] is not False for c in configs):
        return "a run of uncommitted code: what it ran is not known"
    for a, b in zip(configs[::2], configs[1::2], strict=True):
        for key, why in OF_A_PAIR.items():
            if a[key] != b[key]:
                return why
    traces = [c["trace"] for c in configs[::2]]
    if any(t in traces[:i] for i, t in enumerate(traces)):
        return "a trace given twice counts its jobs twice"
    return None


@dataclass(frozen=True, slots=True)
class Pair:
    jobs: int
    on_time_a: int
    on_time_b: int
    only_a: int  # jobs on time in A and not in B
    only_b: int

    @property
    def p(self) -> float:
        return sign_test(self.only_a, self.only_b)


def compare(runs: Sequence[Path]) -> list[Pair]:
    """``runs``: A B [A B ...]. ValueError if they cannot be compared."""
    if len(runs) % 2:
        raise ValueError("give runs in pairs")
    for run in runs:
        if found := problems(run):
            raise ValueError(f"{run} is not reported: {found[0]}")
    if why := unlike([read(run, CONFIG) for run in runs]):
        raise ValueError(why)
    pairs = []
    for run_a, run_b in zip(runs[::2], runs[1::2], strict=True):
        a, b = (on_time_jobs(read_events(run / EVENTS)) for run in (run_a, run_b))
        pairs.append(
            Pair(
                jobs=len(a),
                on_time_a=sum(a.values()),
                on_time_b=sum(b.values()),
                only_a=sum(a[j] and not b[j] for j in a),
                only_b=sum(b[j] and not a[j] for j in a),
            )
        )
    return pairs


def on_time_jobs(events: Iterable[Mapping[str, Any]]) -> dict[str, bool]:
    """Whether each job that arrived was done on time; a failed job was not."""
    jobs: dict[str, bool] = {}
    for e in events:
        if e["ev"] == Ev.JOB_ARRIVED:
            jobs[e["job"]] = False
        elif e["ev"] == Ev.JOB_DONE:
            jobs[e["job"]] = bool(e["on_time"])
    return jobs


def sign_test(only_a: int, only_b: int) -> float:
    """Two-sided exact sign test on the jobs that only one of two systems finished on time."""
    n = only_a + only_b
    tail = sum(math.comb(n, k) for k in range(min(only_a, only_b) + 1)) / 2**n
    return float(min(1.0, 2 * tail))

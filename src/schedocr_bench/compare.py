"""Whether pairs of runs differ in the system alone (``schedocr-bench compare``, D-27)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

# the same in both runs of a pair, by its name in config.json
OF_A_PAIR = {
    "trace": "the runs of a pair must replay one trace",
    "commit": "the runs of a pair must be of one commit",
    "catalog": "the runs of a pair must use one catalog",
    "profile": "the runs of a pair must use one profile",
    "assembly_processes": "the runs of a pair must have as many assembly processes",
}


def unlike(configs: Sequence[Mapping[str, Any]]) -> str | None:
    """``configs``: the config.json of runs A B [A B ...]. Why they are not comparable, or
    None if they are: every A one system and every B another, one budget and worker count,
    no trace twice, and nothing but the system different within a pair."""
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

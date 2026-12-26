"""The report over finished runs (``schedocr-bench report``): a line per run, then mean and
min-max over the repeats of a configuration (04-experiments §4.1)."""

from __future__ import annotations

import itertools
import math
import re
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import NamedTuple

from schedocr.core.units import MIB
from schedocr_bench.metrics import RunMetrics, run_metrics
from schedocr_bench.provenance import same_code
from schedocr_bench.rundir import CONFIG, read
from schedocr_bench.verdict import problems


class Column(NamedTuple):
    title: str
    field: str  # of RunMetrics
    width: int
    digits: int = 0


# to report another metric, add it to RunMetrics and here (and to 04-experiments §4.5)
COLUMNS = (
    Column("fail", "jobs_failed", 4),
    Column("on time", "on_time_rate", 7, 2),
    Column("short", "short_on_time_rate", 5, 2),
    Column("long", "long_on_time_rate", 5, 2),
    Column("good/s", "goodput_pages_s", 6, 3),
    Column("pages/s", "throughput_pages_s", 7, 3),
    Column("p50 s", "page_p50_s", 6, 1),
    Column("p95 s", "page_p95_s", 6, 1),
    Column("short95", "short_job_p95_s", 7, 1),
    Column("OOM", "ooms", 4),
    Column("ld OOM", "load_ooms", 6),
    Column("loads", "loads", 5),
)
NAME_WIDTH = 32


def report(runs: Sequence[Path]) -> Iterator[str]:
    """The report's lines. Also writes each run's metrics into its directory."""
    titles = " ".join(f"{c.title:>{c.width}}" for c in COLUMNS)
    yield f"{'run':{NAME_WIDTH}} {'jobs':>4} {titles} {'held MiB':>8}"
    reported: dict[str, RunMetrics] = {}
    discarded = []
    for run in runs:
        if found := problems(run):
            discarded.append(f"discarded: {run.name} ({'; '.join(found)})")
            continue
        m = reported[run.name] = run_metrics(run)
        cells = " ".join(f"{getattr(m, c.field):{c.width}.{c.digits}f}" for c in COLUMNS)
        held = max(m.reserved_peak_bytes.values(), default=0) // MIB
        yield f"{run.name:{NAME_WIDTH}} {m.jobs:4d} {cells} {held:8d}"
    yield from discarded
    yield from _code_notes([run for run in runs if run.name in reported])
    summary = summarize(reported)
    if any(n > 1 for n, _ in summary.values()):
        yield ""
        yield "mean (min-max) over repeats"
        for config, (n, fields) in summary.items():
            cells = ", ".join(
                f"{name} {mean:.3g} ({low:.3g}-{high:.3g}{'' if k == n else f', of {k}'})"
                for name, (mean, low, high, k) in fields.items()
            )
            yield f"{config} x{n}: {cells}"


def _code_notes(runs: Sequence[Path]) -> Iterator[str]:
    """Runs side by side differ in what the report says they do, or it says so."""
    made_by = {run.name: read(run, CONFIG) for run in runs}
    commits = sorted({str(config.get("commit")) for config in made_by.values()})
    if not all(same_code(a, b) for a, b in itertools.pairwise(commits)):
        yield f"note: these runs were made by different code: {', '.join(c[:7] for c in commits)}"
    if unknown := [name for name, config in made_by.items() if config.get("dirty") is not False]:
        yield f"note: made by code that was not committed: {', '.join(unknown)}"


def configuration(run: str) -> str:
    """The configuration a run directory is a repeat of: its name without ``_r<k>``."""
    return re.sub(r"_r\d+$", "", run)


Summary = tuple[float, float, float, int]  # mean, min, max, over how many repeats


def summarize(
    runs: Mapping[str, RunMetrics],
) -> dict[str, tuple[int, dict[str, Summary]]]:
    """Per configuration: the number of repeats and, per field of COLUMNS, the mean,
    min and max over them (04-experiments §4.1: mean and min-max over repeats). A repeat
    where a field is NaN (no short job done, say) is left out of that field, and the count
    says so; NaN if no repeat has it."""
    groups: dict[str, list[RunMetrics]] = {}
    for name, metrics in runs.items():
        groups.setdefault(configuration(name), []).append(metrics)
    out = {}
    for config, ms in groups.items():
        fields = {}
        for f in (c.field for c in COLUMNS):
            values = [v for m in ms if not math.isnan(v := float(getattr(m, f)))]
            if values:
                fields[f] = (sum(values) / len(values), min(values), max(values), len(values))
            else:
                fields[f] = (math.nan, math.nan, math.nan, 0)
        out[config] = (len(ms), fields)
    return out

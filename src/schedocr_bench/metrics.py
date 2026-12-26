"""Run metrics from an event log (04-experiments §4.5).

Every job that arrived counts in the on-time rate: failed jobs are late.
Rates are over the run's span: from the first arrival to the last job finishing.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from schedocr.core.events import Ev
from schedocr.core.jobs import SHORT_JOB_PAGES
from schedocr.core.units import NS_PER_S
from schedocr.eventlog import read_events


@dataclass(frozen=True, slots=True)
class RunMetrics:
    jobs: int
    pages: int
    jobs_done: int
    jobs_failed: int
    on_time_rate: float
    short_on_time_rate: float  # jobs of <= SHORT_JOB_PAGES pages
    long_on_time_rate: float  # longer jobs
    goodput_pages_s: float  # pages of on-time jobs per second
    throughput_pages_s: float  # pages finished per second
    span_s: float
    page_p50_s: float
    page_p95_s: float
    page_p99_s: float
    short_job_p95_s: float  # latency of jobs of <= SHORT_JOB_PAGES pages
    long_job_s_per_page: float  # median latency per page of longer jobs
    batches: int
    ooms: int  # batches that ran out of memory
    load_ooms: int  # model loads that ran out of memory (an oom event of size 0)
    loads: int
    evictions: int
    # per worker: largest device reading after a batch, above the worker's baseline (device-wide
    # on WSL2: with several workers it includes the others' memory; see reserved_peak_bytes)
    peak_bytes: Mapping[str, int]
    # per worker: the allocator's high-water mark during batches
    reserved_peak_bytes: Mapping[str, int]

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def percentile(values: Sequence[float], q: float) -> float:
    """Nearest-rank percentile (``q`` in 0..100); NaN for no values."""
    if not values:
        return math.nan
    ordered = sorted(values)
    rank = max(1, math.ceil(q / 100 * len(ordered)))
    return ordered[rank - 1]


def compute(events: Iterable[Mapping[str, Any]]) -> RunMetrics:
    arrived: dict[str, Mapping[str, Any]] = {}
    done: dict[str, Mapping[str, Any]] = {}
    failed: set[str] = set()
    page_latency: list[float] = []
    counts: Counter[str] = Counter()
    peaks: dict[str, int] = {}
    reserved: dict[str, int] = {}
    first = last = None
    for e in events:
        ev, ts = e["ev"], e["ts_ns"]
        counts[ev] += 1
        match ev:
            case Ev.OOM if e["size"] == 0:
                counts["load_oom"] += 1
            case Ev.JOB_ARRIVED:
                arrived[e["job"]] = e
                at = e["arrival_ns"]
                first = at if first is None else min(first, at)
            case Ev.JOB_DONE:
                done[e["job"]] = e
                last = ts if last is None else max(last, ts)
            case Ev.JOB_FAILED:
                failed.add(e["job"])
                last = ts if last is None else max(last, ts)
            case Ev.PAGE_DONE:
                page_latency.append(e["latency_ns"] / NS_PER_S)
            case Ev.BATCH_DONE:
                peaks[e["worker"]] = max(peaks.get(e["worker"], 0), e["peak_bytes"])
                held = e.get("reserved_peak_bytes", 0)
                reserved[e["worker"]] = max(reserved.get(e["worker"], 0), held)
    span_s = 0.0 if first is None or last is None else (last - first) / NS_PER_S
    pages = sum(a["pages"] for a in arrived.values())
    on_time = [j for j, e in done.items() if e["on_time"]]

    def is_short(job: str) -> bool:
        return bool(arrived[job]["pages"] <= SHORT_JOB_PAGES)

    def on_time_rate(jobs: list[str]) -> float:
        return sum(j in done and done[j]["on_time"] for j in jobs) / len(jobs) if jobs else math.nan

    short = [e["latency_ns"] / NS_PER_S for j, e in done.items() if is_short(j)]
    long_per_page = [
        e["latency_ns"] / NS_PER_S / arrived[j]["pages"] for j, e in done.items() if not is_short(j)
    ]
    pages_done = len(page_latency)
    rate = (lambda n: n / span_s) if span_s > 0 else (lambda n: math.nan)
    return RunMetrics(
        jobs=len(arrived),
        pages=pages,
        jobs_done=len(done),
        jobs_failed=len(failed),
        on_time_rate=on_time_rate(list(arrived)),
        short_on_time_rate=on_time_rate([j for j in arrived if is_short(j)]),
        long_on_time_rate=on_time_rate([j for j in arrived if not is_short(j)]),
        goodput_pages_s=rate(sum(arrived[j]["pages"] for j in on_time)),
        throughput_pages_s=rate(pages_done),
        span_s=span_s,
        page_p50_s=percentile(page_latency, 50),
        page_p95_s=percentile(page_latency, 95),
        page_p99_s=percentile(page_latency, 99),
        short_job_p95_s=percentile(short, 95),
        long_job_s_per_page=percentile(long_per_page, 50),
        batches=counts[Ev.BATCH_DONE],
        ooms=counts[Ev.OOM] - counts["load_oom"],
        load_ooms=counts["load_oom"],
        loads=counts[Ev.LOAD],
        evictions=counts[Ev.EVICT],
        peak_bytes=peaks,
        reserved_peak_bytes=reserved,
    )


SUMMARY_FIELDS = (
    "on_time_rate", "short_on_time_rate", "long_on_time_rate", "jobs_failed", "goodput_pages_s",
    "throughput_pages_s", "page_p95_s", "short_job_p95_s", "ooms", "load_ooms", "loads",
)  # fmt: skip


def configuration(run: str) -> str:
    """The configuration a run directory is a repeat of: its name without ``_r<k>``."""
    return re.sub(r"_r\d+$", "", run)


Summary = tuple[float, float, float, int]  # mean, min, max, over how many repeats


def summarize(
    runs: Mapping[str, RunMetrics],
) -> dict[str, tuple[int, dict[str, Summary]]]:
    """Per configuration: the number of repeats and, per field of SUMMARY_FIELDS, the mean,
    min and max over them (04-experiments §4.1: mean and min-max over repeats). A repeat
    where a field is NaN (no short job done, say) is left out of that field, and the count
    says so; NaN if no repeat has it."""
    groups: dict[str, list[RunMetrics]] = {}
    for name, metrics in runs.items():
        groups.setdefault(configuration(name), []).append(metrics)
    out = {}
    for config, ms in groups.items():
        fields = {}
        for f in SUMMARY_FIELDS:
            values = [v for m in ms if not math.isnan(v := float(getattr(m, f)))]
            if values:
                fields[f] = (sum(values) / len(values), min(values), max(values), len(values))
            else:
                fields[f] = (math.nan, math.nan, math.nan, 0)
        out[config] = (len(ms), fields)
    return out


def on_time_jobs(events: Iterable[Mapping[str, Any]]) -> dict[str, bool]:
    """Every job that arrived, and whether it was done on time (a failed job was not)."""
    jobs: dict[str, bool] = {}
    for e in events:
        if e["ev"] == Ev.JOB_ARRIVED:
            jobs[e["job"]] = False
        elif e["ev"] == Ev.JOB_DONE:
            jobs[e["job"]] = bool(e["on_time"])
    return jobs


def sign_test(only_a: int, only_b: int) -> float:
    """Two-sided exact sign test on the jobs that only one of two systems finished on time
    (jobs both or neither did say nothing about which is better and are left out)."""
    n = only_a + only_b
    tail = sum(math.comb(n, k) for k in range(min(only_a, only_b) + 1)) / 2**n
    return float(min(1.0, 2 * tail))


def run_metrics(run: Path) -> RunMetrics:
    """Metrics of a result directory; also written to ``run/metrics.json``."""
    metrics = compute(read_events(run / "events.jsonl"))
    (run / "metrics.json").write_text(json.dumps(metrics.as_dict(), indent=2), encoding="utf-8")
    return metrics

"""Run metrics from an event log (04-experiments §4.5).

Every job that arrived counts in the on-time rate: rejected and failed jobs are late.
Rates are over the run's span: from the first arrival to the last job finishing.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from schedocr.core.events import Ev
from schedocr.core.units import NS_PER_S
from schedocr.eventlog import read_events

SHORT_JOB_PAGES = 2  # a job of at most this many pages is "short"


@dataclass(frozen=True, slots=True)
class RunMetrics:
    jobs: int
    pages: int
    jobs_done: int
    jobs_failed: int
    jobs_rejected: int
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
    ooms: int
    loads: int
    evictions: int
    peak_bytes: Mapping[str, int]  # per worker: largest device reading after a batch
    reserved_peak_bytes: Mapping[str, int]  # per worker: the allocator's high-water mark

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
    rejected: set[str] = set()
    page_latency: list[float] = []
    counts: Counter[str] = Counter()
    peaks: dict[str, int] = {}
    reserved: dict[str, int] = {}
    first = last = None
    for e in events:
        ev, ts = e["ev"], e["ts_ns"]
        counts[ev] += 1
        match ev:
            case Ev.JOB_ARRIVED:
                arrived[e["job"]] = e
                first = ts if first is None else min(first, ts)
            case Ev.JOB_DONE:
                done[e["job"]] = e
                last = ts if last is None else max(last, ts)
            case Ev.JOB_FAILED:
                failed.add(e["job"])
                last = ts if last is None else max(last, ts)
            case Ev.JOB_REJECTED:
                rejected.add(e["job"])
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
    pages_done = len(page_latency) or sum(arrived[j]["pages"] for j in done)
    rate = (lambda n: n / span_s) if span_s > 0 else (lambda n: math.nan)
    return RunMetrics(
        jobs=len(arrived),
        pages=pages,
        jobs_done=len(done),
        jobs_failed=len(failed),
        jobs_rejected=len(rejected),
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
        ooms=counts[Ev.OOM],
        loads=counts[Ev.LOAD],
        evictions=counts[Ev.EVICT],
        peak_bytes=peaks,
        reserved_peak_bytes=reserved,
    )


# What a dispatcher run takes from its nodes' logs; jobs come from the dispatcher's own.
NODE_EVENTS = frozenset({Ev.PAGE_DONE, Ev.BATCH_DONE, Ev.OOM, Ev.LOAD, Ev.EVICT})


def run_events(run: Path) -> list[Mapping[str, Any]]:
    """The events of a run. A dispatcher run's jobs are in its own log and its pages and
    batches in its nodes' (``run/<node>/events.jsonl``), with workers named ``node/worker``.
    A page's latency is then counted from its job's arrival at the node."""
    events: list[Mapping[str, Any]] = list(read_events(run / "events.jsonl"))
    for log in sorted(run.glob("*/events.jsonl")):
        node = log.parent.name
        for e in read_events(log, *NODE_EVENTS):
            events.append({**e, "worker": f"{node}/{e['worker']}"} if "worker" in e else e)
    return events


def run_metrics(run: Path) -> RunMetrics:
    """Metrics of a result directory; also written to ``run/metrics.json``."""
    metrics = compute(run_events(run))
    (run / "metrics.json").write_text(json.dumps(metrics.as_dict(), indent=2), encoding="utf-8")
    return metrics

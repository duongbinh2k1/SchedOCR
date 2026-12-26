"""Workload traces: the only input of a run, so every system replays the same workload.

JSON lines: a header, then one job per line::

    {"meta": {"kind": "poisson", "mix": "mixed", "seed": 0, ...}}
    {"job": "j0", "at_s": 0.42,
     "pages": [{"path": "x.png", "index": 0, "width": 1653, "height": 2339}]}

``path`` is relative to the page root given at replay (an image, or a PDF with ``index``).
Generation is pure and seeded.
"""

from __future__ import annotations

import json
import random
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from schedocr.core.units import NS_PER_S
from schedocr_bench.dataset import DatasetPage


@dataclass(frozen=True, slots=True)
class TracePage:
    path: str
    width: int
    height: int
    index: int = 0


@dataclass(frozen=True, slots=True)
class TraceJob:
    job: str
    at_ns: int
    pages: tuple[TracePage, ...]

    def __post_init__(self) -> None:
        if not self.pages:
            raise ValueError(f"{self.job}: a job has at least one page")
        if self.at_ns < 0:
            raise ValueError(f"{self.job}: arrives before the start")


@dataclass(frozen=True, slots=True)
class Trace:
    jobs: tuple[TraceJob, ...]
    meta: Mapping[str, Any] = field(default_factory=dict)

    @property
    def pages(self) -> int:
        return sum(len(j.pages) for j in self.jobs)


@dataclass(frozen=True, slots=True)
class JobShape:
    """Short jobs (1-2 pages) and long documents, as in 04-experiments §4.4."""

    short_share: float = 0.7
    short_pages: tuple[int, int] = (1, 2)
    long_pages: tuple[int, int] = (20, 46)

    @property
    def mean_pages(self) -> float:
        s0, s1 = self.short_pages
        l0, l1 = self.long_pages
        return self.short_share * (s0 + s1) / 2 + (1 - self.short_share) * (l0 + l1) / 2

    def draw(self, rng: random.Random) -> int:
        lo, hi = self.short_pages if rng.random() < self.short_share else self.long_pages
        return rng.randint(lo, hi)


def poisson(
    pages: Sequence[DatasetPage],
    jobs: int,
    pages_per_s: float,
    seed: int,
    shape: JobShape = JobShape(),
    meta: Mapping[str, Any] | None = None,
) -> Trace:
    """``jobs`` jobs with Poisson arrivals offering exactly ``pages_per_s`` pages per second
    (all pages / the last arrival); pages drawn uniformly (with replacement) from ``pages``.

    Job sizes vary from 1 to 46 pages, so a few dozen jobs drawn at the average rate offer
    anywhere from about 0.7 to 1.5 times the load asked for. The arrival times are scaled
    afterwards so that the trace offers the load it is named after; gaps stay exponential."""
    if not pages or jobs < 1 or pages_per_s <= 0:
        raise ValueError("need pages, at least one job and a positive rate")
    rng = random.Random(seed)
    rate_jobs_s = pages_per_s / shape.mean_pages
    t_s = 0.0
    drawn_jobs = []
    for _ in range(jobs):
        t_s += rng.expovariate(rate_jobs_s)
        drawn = [rng.choice(pages) for _ in range(shape.draw(rng))]
        drawn_jobs.append((t_s, drawn))
    total = sum(len(d) for _, d in drawn_jobs)
    scale = total / pages_per_s / t_s
    out = [
        TraceJob(f"j{i}", round(at_s * scale * NS_PER_S), tuple(map(_page, drawn)))
        for i, (at_s, drawn) in enumerate(drawn_jobs)
    ]
    header = {
        "kind": "poisson",
        "jobs": jobs,
        "pages_per_s": pages_per_s,
        "seed": seed,
        "time_scale": scale,  # applied to the drawn arrivals to offer exactly pages_per_s
        "shape": asdict(shape),
        **(meta or {}),
    }
    return Trace(tuple(out), header)


def each_page_once(
    pages: Sequence[DatasetPage],
    pages_per_s: float,
    seed: int,
    meta: Mapping[str, Any] | None = None,
) -> Trace:
    """Every page once, as a one-page job, in random order with Poisson arrivals (smoke runs)."""
    rng = random.Random(seed)
    order = list(pages)
    rng.shuffle(order)
    t_s = 0.0
    out = []
    for i, page in enumerate(order):
        t_s += rng.expovariate(pages_per_s)
        out.append(TraceJob(f"j{i}", round(t_s * NS_PER_S), (_page(page),)))
    header = {"kind": "each_page_once", "pages_per_s": pages_per_s, "seed": seed, **(meta or {})}
    return Trace(tuple(out), header)


def _page(p: DatasetPage) -> TracePage:
    return TracePage(p.image, p.width, p.height)


def write_trace(trace: Trace, path: Path) -> None:
    """Refuses to replace another trace: runs that replayed the one there name it."""
    records: list[dict[str, Any]] = [{"meta": dict(trace.meta)}]
    for j in trace.jobs:
        pages = [asdict(p) for p in j.pages]
        records.append({"job": j.job, "at_s": j.at_ns / NS_PER_S, "pages": pages})
    text = "".join(json.dumps(r) + "\n" for r in records)
    if path.exists():
        if path.read_text(encoding="utf-8") != text:
            raise FileExistsError(f"{path} holds another trace than this one: move it away")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def read_trace(path: Path) -> Trace:
    meta: dict[str, Any] = {}
    jobs = []
    with path.open(encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            if "meta" in record:
                meta = record["meta"]
                continue
            try:
                jobs.append(
                    TraceJob(
                        str(record["job"]),
                        round(float(record["at_s"]) * NS_PER_S),
                        tuple(TracePage(**p) for p in record["pages"]),
                    )
                )
            except (KeyError, TypeError, ValueError) as e:
                raise ValueError(f"{path}:{n}: {e}") from e
    if len({j.job for j in jobs}) != len(jobs):
        raise ValueError(f"{path}: duplicate job ids")
    return Trace(tuple(sorted(jobs, key=lambda j: j.at_ns)), meta)

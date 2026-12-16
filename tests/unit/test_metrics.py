"""Run metrics from the event log (04-experiments §4.5)."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from schedocr.bench.metrics import compute, percentile

S = 1_000_000_000


def arrived(job: str, pages: int, at: float) -> dict[str, object]:
    return {"ev": "job_arrived", "ts_ns": int(at * S), "job": job, "pages": pages}


def done(job: str, at: float, latency: float, on_time: bool) -> dict[str, object]:
    return {"ev": "job_done", "ts_ns": int(at * S), "job": job,
            "latency_ns": int(latency * S), "on_time": on_time}  # fmt: skip


def test_on_time_rates_count_every_arrived_job() -> None:
    events = [
        arrived("short-ok", 1, 0), arrived("short-late", 2, 0), arrived("short-rejected", 1, 0),
        arrived("long-ok", 10, 0), arrived("long-failed", 10, 0),
        {"ev": "job_rejected", "ts_ns": 0, "job": "short-rejected"},
        {"ev": "job_failed", "ts_ns": 5 * S, "job": "long-failed"},
        done("short-ok", 1, 1, True), done("short-late", 30, 30, False),
        done("long-ok", 40, 40, True),
    ]  # fmt: skip
    m = compute(events)
    assert (m.jobs, m.jobs_done, m.jobs_failed, m.jobs_rejected) == (5, 3, 1, 1)
    assert m.on_time_rate == pytest.approx(2 / 5)
    assert m.short_on_time_rate == pytest.approx(1 / 3)
    assert m.long_on_time_rate == pytest.approx(1 / 2)
    # no page events (a dispatcher's log): throughput from finished jobs' pages
    assert m.throughput_pages_s == pytest.approx(13 / 40)
    assert m.goodput_pages_s == pytest.approx(11 / 40)


def test_percentile_is_nearest_rank() -> None:
    assert percentile([3, 1, 2, 4], 50) == 2
    assert percentile([3, 1, 2, 4], 95) == 4
    assert math.isnan(percentile([], 50))


def test_provenance_names_the_commit_and_command() -> None:
    from schedocr.bench.provenance import provenance

    p = provenance()
    assert p["commit"] and len(p["commit"]) == 40 and isinstance(p["argv"], list)


def test_an_overwrite_leaves_nothing_of_the_run_before(tmp_path: Path) -> None:
    from schedocr.bench.replay import RESULT_FILES, prepare_out

    for name in RESULT_FILES:
        (tmp_path / name).write_text("old")
    prepare_out(tmp_path, overwrite=True)
    assert not [f for f in tmp_path.iterdir() if f.is_file()]

"""Run metrics from the event log (04-experiments §4.5)."""

from __future__ import annotations

import math

import pytest

from bench_support import S, arrived, done
from schedocr_bench.metrics import compute, percentile


def test_on_time_rates_count_every_arrived_job() -> None:
    events = [
        arrived("short-ok", 1, 0), arrived("short-late", 2, 0), arrived("short-failed", 1, 0),
        arrived("long-ok", 10, 0), arrived("long-failed", 10, 0),
        {"ev": "job_failed", "ts_ns": 0, "job": "short-failed"},
        {"ev": "job_failed", "ts_ns": 5 * S, "job": "long-failed"},
        done("short-ok", 1, 1, True), done("short-late", 30, 30, False),
        done("long-ok", 40, 40, True),
    ]  # fmt: skip
    m = compute(events)
    assert (m.jobs, m.jobs_done, m.jobs_failed) == (5, 3, 2)
    assert m.on_time_rate == pytest.approx(2 / 5)
    assert m.short_on_time_rate == pytest.approx(1 / 3)
    assert m.long_on_time_rate == pytest.approx(1 / 2)
    assert m.goodput_pages_s == pytest.approx(11 / 40)


def test_a_run_lasts_until_its_last_job_ends_done_or_failed() -> None:
    page = {"ev": "page_done", "ts_ns": 0, "latency_ns": S}
    # a page of the failed job was finished: work done, so it counts for throughput alone
    events = [arrived("a", 1, 0), arrived("b", 3, 0), page, done("a", 10, 10, True), page,
              {"ev": "job_failed", "ts_ns": 20 * S, "job": "b"}]  # fmt: skip
    m = compute(events)
    assert m.span_s == 20
    assert m.throughput_pages_s == pytest.approx(2 / 20)
    assert m.goodput_pages_s == pytest.approx(1 / 20)


def test_batch_and_load_ooms_are_counted_apart() -> None:
    oom = {"ev": "oom", "ts_ns": 0, "worker": "w0", "model": "m", "room_bytes": 0}
    m = compute([{**oom, "size": 4}, {**oom, "size": 1}, {**oom, "size": 0}])
    assert (m.ooms, m.load_ooms) == (2, 1)


def test_percentile_is_nearest_rank() -> None:
    assert percentile([3, 1, 2, 4], 50) == 2
    assert percentile([3, 1, 2, 4], 95) == 4
    assert math.isnan(percentile([], 50))

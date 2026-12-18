"""Run metrics from the event log (04-experiments §4.5)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from schedocr.bench.metrics import compute, percentile, run_metrics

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


def write_log(path: Path, events: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(e) + "\n" for e in events))


def test_a_dispatcher_run_takes_pages_and_batches_from_its_nodes(tmp_path: Path) -> None:
    write_log(tmp_path / "events.jsonl", [arrived("a", 2, 0), done("a", 10, 10, True)])
    batch = {"ev": "batch_done", "ts_ns": 2 * S, "worker": "w0", "peak_bytes": 5,
             "reserved_peak_bytes": 7}  # fmt: skip
    for node, latency in (("n1", 4), ("n2", 8)):
        page = {"ev": "page_done", "ts_ns": latency * S, "latency_ns": latency * S}
        job = {"ev": "job_done", "ts_ns": 9 * S, "job": "a", "latency_ns": 9 * S, "on_time": True}
        write_log(tmp_path / node / "events.jsonl", [batch, page, job])
    m = run_metrics(tmp_path)
    assert m.jobs == 1 and m.jobs_done == 1  # jobs from the dispatcher only
    assert (m.page_p50_s, m.page_p95_s) == (4, 8)
    assert m.batches == 2 and m.reserved_peak_bytes == {"n1/w0": 7, "n2/w0": 7}

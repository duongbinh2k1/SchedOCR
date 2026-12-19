"""Run metrics from the event log (04-experiments §4.5)."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from schedocr_bench.metrics import compute, configuration, percentile, summarize

S = 1_000_000_000


def arrived(job: str, pages: int, at: float) -> dict[str, object]:
    return {"ev": "job_arrived", "ts_ns": int(at * S), "job": job, "pages": pages,
            "arrival_ns": int(at * S)}  # fmt: skip


def done(job: str, at: float, latency: float, on_time: bool) -> dict[str, object]:
    return {"ev": "job_done", "ts_ns": int(at * S), "job": job,
            "latency_ns": int(latency * S), "on_time": on_time}  # fmt: skip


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


def test_batch_and_load_ooms_are_counted_apart() -> None:
    oom = {"ev": "oom", "ts_ns": 0, "worker": "w0", "model": "m", "room_bytes": 0}
    m = compute([{**oom, "size": 4}, {**oom, "size": 1}, {**oom, "size": 0}])
    assert (m.ooms, m.load_ooms) == (2, 1)


def test_repeats_are_summarized_per_configuration() -> None:
    def metrics(job_done: bool) -> object:
        return compute([arrived("a", 1, 0), arrived("b", 1, 0),
                        done("a", 1, 1, True), done("b", 2, 2, job_done)])  # fmt: skip

    runs = {"P_4g_r1": metrics(True), "P_4g_r2": metrics(False), "B0_4g_r1": metrics(True)}
    summary = summarize(runs)  # type: ignore[arg-type]
    assert configuration("P_4g_r12") == "P_4g"
    n, fields = summary["P_4g"]
    assert n == 2 and fields["on_time_rate"] == pytest.approx((0.75, 0.5, 1.0))
    assert summary["B0_4g"][0] == 1


def test_percentile_is_nearest_rank() -> None:
    assert percentile([3, 1, 2, 4], 50) == 2
    assert percentile([3, 1, 2, 4], 95) == 4
    assert math.isnan(percentile([], 50))


def test_provenance_names_the_commit_and_command() -> None:
    from schedocr_bench.provenance import provenance

    p = provenance()
    assert p["commit"] and len(p["commit"]) == 40 and isinstance(p["argv"], list)


def test_an_overwrite_leaves_nothing_of_the_run_before(tmp_path: Path) -> None:
    from schedocr_bench.replay import RESULT_FILES, prepare_out

    for name in RESULT_FILES:
        (tmp_path / name).write_text("old")
    prepare_out(tmp_path, overwrite=True)
    assert not [f for f in tmp_path.iterdir() if f.is_file()]


def test_provenance_counts_code_changes_not_docs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import subprocess

    from schedocr_bench import provenance as module

    git = ["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.py").write_text("x = 1\n")
    subprocess.run([*git, "add", "-A"], check=True)
    subprocess.run([*git, "commit", "-qm", "a"], check=True)
    monkeypatch.setattr(module, "HERE", tmp_path / "src")
    (tmp_path / "notes.md").write_text("draft\n")
    assert module.provenance()["dirty"] is False  # docs do not make a run's code unknown
    (tmp_path / "src" / "a.py").write_text("x = 2\n")
    assert module.provenance()["dirty"] is True

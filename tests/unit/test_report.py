"""The report over runs, and the comparison of pairs of them."""

from __future__ import annotations

import math
from dataclasses import fields
from pathlib import Path
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner, Result

from bench_support import arrived, done, finished_run
from schedocr_bench import report as module
from schedocr_bench.cli import app
from schedocr_bench.compare import on_time_jobs, sign_test
from schedocr_bench.metrics import RunMetrics, compute
from schedocr_bench.report import COLUMNS, configuration, summarize


def test_every_column_is_a_metric() -> None:
    assert {c.field for c in COLUMNS} <= {f.name for f in fields(RunMetrics)}


def test_runs_are_reported_with_their_repeats_and_the_others_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    jobs = [arrived("a", 1, 0), arrived("b", 1, 0), done("a", 1, 1, True)]
    runs = [
        finished_run(tmp_path / "P_4g_r1", *jobs, done("b", 2, 2, True), commit="c1", dirty=False),
        finished_run(tmp_path / "P_4g_r2", *jobs, done("b", 2, 2, False), commit="c2", dirty=False),
        finished_run(tmp_path / "B0_4g_r1", *jobs),
    ]
    (runs[2] / "client.json").unlink()

    def report() -> list[str]:
        return CliRunner().invoke(app, ["report", *map(str, runs)]).output.splitlines()

    monkeypatch.setattr(module, "same_code", lambda a, b: True)
    title, first, second, left_out, _, _, mean = report()
    assert title.split()[:4] == ["run", "jobs", "fail", "on"]
    assert first.split()[:4] == ["P_4g_r1", "2", "0", "1.00"]
    assert second.split()[3] == "0.50"
    assert left_out == "discarded: B0_4g_r1 (no client report)"
    assert mean.startswith("P_4g x2: ") and "on_time_rate 0.75 (0.5-1)" in mean
    assert (runs[0] / "metrics.json").exists() and not (runs[2] / "metrics.json").exists()
    # one that broke off while its verdict was written has no word to say for itself
    verdict = (runs[1] / "verdict.json").read_text()
    for broken in (verdict[:9], ""):
        (runs[1] / "verdict.json").write_text(broken)
        assert "discarded: P_4g_r2 (it broke off: it left no verdict)" in report()
    (runs[1] / "verdict.json").write_text(verdict)
    # side by side, runs of different code are not the same system
    monkeypatch.setattr(module, "same_code", lambda a, b: False)
    assert "note: these runs were made by different code: c1, c2" in report()
    (runs[1] / "config.json").write_text('{"watch_memory": false, "commit": "c1", "dirty": true}')
    assert "note: made by code that was not committed: P_4g_r2" in report()


def test_repeats_are_summarized_per_configuration() -> None:
    def metrics(job_done: bool) -> object:
        return compute([arrived("a", 1, 0), arrived("b", 1, 0),
                        done("a", 1, 1, True), done("b", 2, 2, job_done)])  # fmt: skip

    runs = {"P_4g_r1": metrics(True), "P_4g_r2": metrics(False), "B0_4g_r1": metrics(True)}
    summary = summarize(runs)  # type: ignore[arg-type]
    assert configuration("P_4g_r12") == "P_4g"
    n, fields = summary["P_4g"]
    assert n == 2 and fields["on_time_rate"] == pytest.approx((0.75, 0.5, 1.0, 2))
    assert summary["B0_4g"][0] == 1


def test_a_repeat_without_a_value_is_left_out_of_that_field_only() -> None:
    def metrics(short: float) -> object:
        return SimpleNamespace(**{**{c.field: 1.0 for c in COLUMNS}, "short_on_time_rate": short})

    for order in (["r1", "r2", "r3"], ["r3", "r2", "r1"]):
        values = {"r1": math.nan, "r2": 0.5, "r3": 1.0}
        runs = {f"P_{r}": metrics(values[r]) for r in order}
        n, fields = summarize(runs)["P"]  # type: ignore[arg-type]
        assert n == 3 and fields["short_on_time_rate"] == pytest.approx((0.75, 0.5, 1.0, 2))
        assert fields["on_time_rate"] == (1.0, 1.0, 1.0, 3)
    _, none = summarize({"P_r1": metrics(math.nan)})["P"]  # type: ignore[dict-item]
    assert math.isnan(none["short_on_time_rate"][0]) and none["short_on_time_rate"][3] == 0


def test_report_refuses_two_runs_of_one_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for parent in ("a", "b"):
        (tmp_path / parent / "P_4g_r1").mkdir(parents=True)
    runs = [str(tmp_path / parent / "P_4g_r1") for parent in ("a", "b")]
    result = CliRunner().invoke(app, ["report", *runs])
    assert result.exit_code == 2 and "P_4g_r1" in result.output
    # one directory given twice, however spelt, is one run
    monkeypatch.chdir(tmp_path)
    result = CliRunner().invoke(app, ["report", runs[0], "a/P_4g_r1"])
    assert result.exit_code == 0 and "runs named alike" not in result.output


def test_a_failed_or_late_job_is_not_on_time() -> None:
    events = [arrived(j, 1, 0) for j in ("a", "b", "c")]
    events += [done("a", 1, 1, True), done("b", 9, 9, False), {"ev": "job_failed", "job": "c"}]
    assert on_time_jobs(events) == {"a": True, "b": False, "c": False}


@pytest.mark.parametrize(
    ("a", "b", "p"), [(1, 6, 0.125), (6, 1, 0.125), (0, 5, 0.0625), (3, 3, 1.0), (0, 0, 1.0)]
)
def test_the_sign_test_is_two_sided_and_exact(a: int, b: int, p: float) -> None:
    assert sign_test(a, b) == pytest.approx(p)


def _run(
    path: Path, on_time: str, system: str, seed: int = 1, budget: int = 8, **other: object
) -> Path:
    """A run of jobs j0, j1, ...: "1" on time, "0" late."""
    events = [arrived(f"j{i}", 1, 0) for i in range(len(on_time))]
    events += [done(f"j{i}", 1, 1, c == "1") for i, c in enumerate(on_time)]
    config = {
        "trace": {"seed": seed}, "switches": {"order": system},
        "budget_bytes": budget, "workers": 1, "commit": "c1", "dirty": False,
        "catalog": "c.yaml", "profile": "p.yaml", "assembly_processes": 2, **other,
    }  # fmt: skip
    return finished_run(path, *events, **config)


def test_compare_counts_the_jobs_only_one_run_finished_on_time(tmp_path: Path) -> None:
    def compare(*runs: Path) -> Result:
        return CliRunner().invoke(app, ["compare", *map(str, runs)])

    def said(result: Result) -> str:  # without the box an error is drawn in, and its breaks
        return " ".join(result.output.replace("│", " ").split())

    a1, b1 = _run(tmp_path / "a1", "1000", "fifo"), _run(tmp_path / "b1", "0111", "edf")
    a2, b2 = _run(tmp_path / "a2", "1100", "fifo", 2), _run(tmp_path / "b2", "1111", "edf", 2)
    out = compare(a1, b1, a2, b2)
    assert out.exit_code == 0, out.output
    first, second, pooled = out.output.splitlines()
    assert "a1 1, b1 3 of 4" in first and "1 against 3" in first
    assert "0 against 2" in second
    assert pooled.startswith("all pairs: 1 against 5 (p = 0.219")

    other_budget = _run(tmp_path / "b3", "1111", "edf", 1, budget=4)
    for runs, why in (
        ((a1, b1, a2), "in pairs"),
        ((a1, b2), "one trace"),
        ((a1, b1, b2, a2), "one system"),
        ((a1, a1), "the same system"),
        ((a1, other_budget), "different budgets"),
        ((a1, b1, a1, b1), "counts its jobs twice"),
        ((a1, _run(tmp_path / "b4", "1111", "edf", dirty=True)), "uncommitted code"),
        ((a1, _run(tmp_path / "b5", "1111", "edf", commit="c2")), "of one commit"),
        ((a1, _run(tmp_path / "b6", "1111", "edf", profile="q.yaml")), "one profile"),
        ((a1, _run(tmp_path / "b7", "1111", "edf", catalog="d.yaml")), "one catalog"),
        ((a1, _run(tmp_path / "b8", "1111", "edf", assembly_processes=3)), "assembly processes"),
    ):
        refused = compare(*runs)
        assert refused.exit_code == 2 and why in said(refused), (why, said(refused))
    (b1 / "client.json").unlink()
    assert "is not reported: no client report" in said(compare(a1, b1))

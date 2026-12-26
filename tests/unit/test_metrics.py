"""Run metrics from the event log (04-experiments §4.5)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
from typer.testing import CliRunner, Result

from schedocr_bench.metrics import (
    compute,
    configuration,
    on_time_jobs,
    percentile,
    sign_test,
    summarize,
)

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
    from types import SimpleNamespace

    from schedocr_bench.metrics import SUMMARY_FIELDS

    def metrics(short: float) -> object:
        return SimpleNamespace(
            **{**dict.fromkeys(SUMMARY_FIELDS, 1.0), "short_on_time_rate": short}
        )

    for order in (["r1", "r2", "r3"], ["r3", "r2", "r1"]):
        values = {"r1": math.nan, "r2": 0.5, "r3": 1.0}
        runs = {f"P_{r}": metrics(values[r]) for r in order}
        n, fields = summarize(runs)["P"]  # type: ignore[arg-type]
        assert n == 3 and fields["short_on_time_rate"] == pytest.approx((0.75, 0.5, 1.0, 2))
        assert fields["on_time_rate"] == (1.0, 1.0, 1.0, 3)
    _, none = summarize({"P_r1": metrics(math.nan)})["P"]  # type: ignore[dict-item]
    assert math.isnan(none["short_on_time_rate"][0]) and none["short_on_time_rate"][3] == 0


def test_percentile_is_nearest_rank() -> None:
    assert percentile([3, 1, 2, 4], 50) == 2
    assert percentile([3, 1, 2, 4], 95) == 4
    assert math.isnan(percentile([], 50))


def test_provenance_names_the_commit_and_command() -> None:
    from schedocr_bench.provenance import provenance

    p = provenance()
    assert p["commit"] and len(p["commit"]) == 40 and isinstance(p["argv"], list)
    assert p["packages"]["numpy"] and set(p["packages"]) >= {"paddlepaddle-gpu", "paddlex"}
    import cv2  # two packages provide it: the version is that of the module in use

    assert p["packages"]["cv2"] == cv2.__version__


def test_an_overwrite_leaves_nothing_of_the_run_before(tmp_path: Path) -> None:
    from schedocr_bench.replay import RESULT_FILES, prepare_out

    # what problems() and compute() read must be among them
    assert {"events.jsonl", "memory.json", "client.json", "verdict.json"} <= set(RESULT_FILES)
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


def test_report_refuses_two_runs_of_one_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from typer.testing import CliRunner

    from schedocr_bench.cli import app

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
    path.mkdir()
    events = [{**arrived(f"j{i}", 1, 0), "ts_ns": 0} for i in range(len(on_time))]
    events += [done(f"j{i}", 1, 1, c == "1") for i, c in enumerate(on_time)]
    (path / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    config = {
        "trace": {"seed": seed}, "switches": {"order": system},
        "budget_bytes": budget, "workers": 1, "commit": "c1", "dirty": False,
        "catalog": "c.yaml", "profile": "p.yaml", "assembly_processes": 2,
        "metrics_scrapes": 9, **other,
    }  # fmt: skip
    (path / "config.json").write_text(json.dumps(config))
    return path


def test_compare_counts_the_jobs_only_one_run_finished_on_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from schedocr_bench import verdict
    from schedocr_bench.cli import app

    def compare(*runs: Path) -> Result:
        return CliRunner().invoke(app, ["compare", *map(str, runs)])

    def said(result: Result) -> str:  # without the box an error is drawn in, and its breaks
        return " ".join(result.output.replace("│", " ").split())

    a1, b1 = _run(tmp_path / "a1", "1000", "fifo"), _run(tmp_path / "b1", "0111", "edf")
    a2, b2 = _run(tmp_path / "a2", "1100", "fifo", 2), _run(tmp_path / "b2", "1111", "edf", 2)
    # as they are, these runs did not pass their checks: they are not compared
    assert "is not reported" in said(compare(a1, b1))
    monkeypatch.setattr(verdict, "problems", lambda run: [])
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
    # read by a monitor in one run only: said, not refused
    unread = _run(tmp_path / "b9", "1111", "edf", metrics_scrapes=0)
    noted = compare(a1, unread)
    assert noted.exit_code == 0 and "during only one of a1, b9" in said(noted)
    assert "note" not in out.output

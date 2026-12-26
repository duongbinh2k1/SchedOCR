"""Whether a run is reported, and the client's report on the load it offered."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from schedocr.core.units import GIB
from schedocr_bench.client import (
    MAX_ARRIVAL_LAG_MS,
    MAX_ARRIVAL_LAG_P95_MS,
    Played,
    Sent,
    report,
)
from schedocr_bench.memory_check import SAMPLE_EVERY_S, MemoryCheck
from schedocr_bench.tracking import params_of
from schedocr_bench.verdict import Outcome, outcome, problems, write_verdict

MS = 1_000_000


def ended_run(tmp_path: Path) -> Path:
    """It passes every check, and has no verdict yet."""
    (tmp_path / "events.jsonl").write_text('{"ev": "run_end", "ts_ns": 1, "run_id": "r"}\n')
    (tmp_path / "config.json").write_text('{"watch_memory": false}')
    (tmp_path / "client.json").write_text('{"ok": true}')
    return tmp_path


def test_a_problem_known_only_during_the_run_stays_with_it(tmp_path: Path) -> None:
    run = ended_run(tmp_path)
    assert problems(run) == ["it broke off: it left no verdict"]
    assert write_verdict(run) == problems(run) == []
    assert write_verdict(run, ["the server exited with 1"]) == ["the server exited with 1"]
    assert problems(run) == ["the server exited with 1"]  # as report and MLflow see it
    assert json.loads((run / "verdict.json").read_text())["ok"] is False


def test_a_run_turns_out_reported_or_not_and_the_first_two_reasons_ask_for_another_try(
    tmp_path: Path,
) -> None:
    run = ended_run(tmp_path)
    assert outcome(run) == Outcome.CRASHED  # no verdict: it never came to its end
    write_verdict(run)
    assert outcome(run) == Outcome.REPORTED
    write_verdict(run, ["the server exited with 1"])
    assert outcome(run) == Outcome.UNREPORTED
    (run / "cpu.json").write_text('{"ok": false}')
    assert len(write_verdict(run)) == 1 and outcome(run) == Outcome.DISTURBED
    write_verdict(run, ["the run broke off: x"], broke_off=True)
    assert outcome(run) == Outcome.CRASHED


def test_a_run_that_did_not_end_or_was_cut_short_is_not_reported(tmp_path: Path) -> None:
    run = ended_run(tmp_path)
    write_verdict(run)
    (run / "events.jsonl").unlink()
    assert problems(run) == ["the run did not end"]
    (run / "events.jsonl").write_text('{"ev": "run_end", "ts_ns": 1, "run_id": "r"}\n{"ev": "ba')
    assert problems(run) == ["the event log is cut short"]  # the cut line is left out
    (run / "client.json").unlink()
    assert "no client report" in problems(run)


def test_the_load_offered_is_judged_by_when_the_server_stamped_each_job() -> None:
    sends = [Sent("a", 0, 1 * MS, 2 * MS, 202), Sent("b", 100 * MS, 101 * MS, 103 * MS, 202)]
    start = 5_000 * MS
    on_time = report(Played(start, sends), {"a": start + 3 * MS, "b": start + 104 * MS})
    assert on_time.ok and on_time.arrival_lag_max_ms == 4
    late = report(Played(start, sends), {"a": start + 3 * MS, "b": start + 700 * MS})
    assert not late.ok and late.arrival_lag_max_ms > MAX_ARRIVAL_LAG_MS
    early = report(Played(start, sends), {"a": start, "b": start - 600 * MS})
    assert not early.ok and early.arrival_lag_max_ms == 700
    refused = report(Played(start, [*sends[:1], Sent("b", 0, 0, 0, 503)]), {"a": start})
    assert not refused.ok and refused.accepted == 1
    # accepted, and never seen by the node
    assert not report(Played(start, sends), {"a": start}).ok


def test_one_late_job_does_not_throw_a_run_away_but_many_or_a_very_late_one_does() -> None:
    # twenty jobs: a nearest-rank p99 is the slowest one
    start = 5_000 * MS

    def played(lags_ms: list[int]) -> tuple[Played, dict[str, int]]:
        sends = [Sent(f"j{i}", i * 1000 * MS, i * 1000 * MS, i * 1000 * MS, 202) for i in range(20)]
        return Played(start, sends), {
            f"j{i}": start + i * 1000 * MS + lag * MS for i, lag in enumerate(lags_ms)
        }

    one_hiccup = report(*played([2] * 19 + [67]))
    assert one_hiccup.ok and one_hiccup.arrival_lag_max_ms == 67
    many_late = report(*played([2] * 18 + [int(MAX_ARRIVAL_LAG_P95_MS) + 10] * 2))
    assert not many_late.ok and many_late.arrival_lag_p95_ms > MAX_ARRIVAL_LAG_P95_MS
    one_very_late = report(*played([2] * 19 + [int(MAX_ARRIVAL_LAG_MS) + 1]))
    assert not one_very_late.ok


def test_a_run_s_configuration_becomes_flat_parameters() -> None:
    config = {
        "workers": 2,
        "switches": {"order": "edf"},
        "argv": ["cli.py", "replay", "t.jsonl", "--out", "o"],
        "trace": {"seed": 1},
        "server": {"clock_origin_ns": 5, "allocator_limit_bytes": 7},
    }
    assert params_of(config) == {
        "workers": "2",
        "switches.order": "edf",
        "trace.seed": "1",
        "trace.file": "t.jsonl",
        "server.allocator_limit_bytes": "7",
    }


def test_a_run_that_breaks_off_still_gets_a_verdict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from schedocr_bench import replay as replay_module

    def broken(*_: object) -> list[str]:
        raise RuntimeError("the server was not ready")

    monkeypatch.setattr(replay_module, "_serve_and_play", broken)
    monkeypatch.setattr(replay_module, "_start_run", lambda trace, cfg: cfg.out.mkdir())
    cfg = SimpleNamespace(out=tmp_path / "run", watch_memory=False)
    found = replay_module.replay(None, cfg)  # type: ignore[arg-type]
    assert found[0] == "the run broke off: RuntimeError('the server was not ready')"
    assert outcome(tmp_path / "run") == Outcome.CRASHED


def test_a_run_on_a_busy_gpu_breaks_off_before_its_server_starts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from schedocr_bench import memory_check
    from schedocr_bench import replay as replay_module
    from schedocr_bench.memory_check import DeviceWatch

    monkeypatch.setattr(memory_check, "FREE_POLL_S", 0.001)
    busy = DeviceWatch(tmp_path, lambda: 3 * GIB, 16 * GIB, read_busy=lambda: 2 * GIB,
                       every_s=0.001, free_wait_s=0.01)  # fmt: skip
    monkeypatch.setattr(replay_module, "nvml_watch", lambda out, device: busy)
    served: list[bool] = []

    def serve(*_: object) -> list[str]:
        served.append(True)
        return []

    monkeypatch.setattr(replay_module, "_serve_and_play", serve)
    monkeypatch.setattr(replay_module, "_start_run", lambda trace, cfg: cfg.out.mkdir())
    cfg = SimpleNamespace(
        out=tmp_path / "run", watch_memory=True, node=SimpleNamespace(device_index=0)
    )
    found = replay_module.replay(None, cfg)  # type: ignore[arg-type]
    assert found[0].startswith(
        "the run broke off: GpuBusyError('the GPU is busy: processes use 2048 MiB"
    )
    assert not served  # no server was started on it


def test_a_memory_check_without_its_samples_fails() -> None:
    check = MemoryCheck(1, 4 * GIB, 0, GIB, 16 * GIB, {}, samples=10, watched_s=100.0)
    assert check.within_budget and not check.sampled and not check.ok
    # a quarter of the samples due in that time is enough, less is not
    due = 100.0 / SAMPLE_EVERY_S
    for share, enough in ((0.26, True), (0.24, False)):
        some = MemoryCheck(1, 4 * GIB, 0, GIB, 16 * GIB, {}, int(share * due), 100.0)
        assert some.sampled is enough
    stopped = MemoryCheck(1, 4 * GIB, 0, GIB, 16 * GIB, {}, 5000, 100.0, "NVMLError()")
    assert not stopped.ok
    assert MemoryCheck(1, 4 * GIB, 0, GIB, 16 * GIB, {}, 5000, 100.0).ok


def test_a_taken_port_breaks_the_run_off_before_any_server_starts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import socket

    from schedocr_bench import replay as replay_module

    monkeypatch.setattr(replay_module, "_start_run", lambda trace, cfg: cfg.out.mkdir())
    monkeypatch.setattr(replay_module, "_server", lambda *a: pytest.fail("a server started"))
    with socket.create_server(("127.0.0.1", 0)) as taken:
        port = taken.getsockname()[1]
        cfg = SimpleNamespace(out=tmp_path / "run", watch_memory=False, port=port)
        found = replay_module.replay(None, cfg)  # type: ignore[arg-type]
    assert outcome(tmp_path / "run") == Outcome.CRASHED and f"port {port} is taken" in found[0]

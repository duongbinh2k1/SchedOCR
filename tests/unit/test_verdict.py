"""Whether a run is reported, and the client's report on the load it offered."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from schedocr.core.units import GIB, MIB
from schedocr_bench.client import MAX_ARRIVAL_LAG_MS, Played, Sent, report
from schedocr_bench.memory_check import MemoryCheck
from schedocr_bench.tracking import params_of
from schedocr_bench.verdict import problems, write_verdict

MS = 1_000_000


def ended_run(tmp_path: Path) -> Path:
    (tmp_path / "events.jsonl").write_text('{"ev": "run_end", "ts_ns": 1, "run_id": "r"}\n')
    (tmp_path / "config.json").write_text('{"watch_memory": false}')
    (tmp_path / "client.json").write_text('{"ok": true}')
    return tmp_path


def test_a_problem_known_only_during_the_run_stays_with_it(tmp_path: Path) -> None:
    run = ended_run(tmp_path)
    assert problems(run) == []
    assert write_verdict(run, ["the server exited with 1"]) == ["the server exited with 1"]
    assert problems(run) == ["the server exited with 1"]  # as report and MLflow see it
    assert json.loads((run / "verdict.json").read_text())["ok"] is False


def test_a_run_that_did_not_end_or_was_cut_short_is_not_reported(tmp_path: Path) -> None:
    run = ended_run(tmp_path)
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
    late = report(Played(start, sends), {"a": start + 3 * MS, "b": start + 200 * MS})
    assert not late.ok and late.arrival_lag_max_ms > MAX_ARRIVAL_LAG_MS
    refused = report(Played(start, [*sends[:1], Sent("b", 0, 0, 0, 503)]), {"a": start})
    assert not refused.ok and refused.accepted == 1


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
    assert found[0].startswith("CRASHED: RuntimeError('the server was not ready')")
    assert json.loads((tmp_path / "run" / "verdict.json").read_text())["ok"] is False


def test_a_memory_check_without_its_samples_fails() -> None:
    check = MemoryCheck(1, 4 * GIB, 0, GIB, 16 * GIB, {}, samples=10, watched_s=100.0)
    assert check.within_budget and not check.sampled and not check.ok
    stopped = MemoryCheck(1, 4 * GIB, 0, GIB, 16 * GIB, {}, 5000, 100.0, "NVMLError()")
    assert not stopped.ok
    assert MemoryCheck(1, 4 * GIB, 0, GIB, 16 * GIB, {}, 5000, 100.0).ok


def test_a_run_started_on_a_busy_gpu_fails_the_memory_check() -> None:
    # 3 GiB held by something else when the run started: within budget only thanks to it
    busy = MemoryCheck(1, 4 * GIB, 3 * GIB, 7 * GIB, 16 * GIB, {}, 5000, 100.0, None, 3 * GIB)
    assert busy.within_budget and not busy.free_at_start and not busy.ok
    # an idle desktop: NVML's total use (1.1 GiB, the driver's reservation included) is
    # above 1 GiB, what processes use (0.9 GiB) is not
    idle = MemoryCheck(1, 4 * GIB, 1126 * MIB, 5 * GIB, 16 * GIB, {}, 5000, 100.0, None, 900 * MIB)
    assert idle.ok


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
    assert found[0].startswith("CRASHED") and f"port {port} is taken" in found[0]

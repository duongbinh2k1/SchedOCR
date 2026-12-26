"""The after-the-fact memory check of a run (04-experiments §4.1), without a GPU."""

from __future__ import annotations

import itertools
import time
from pathlib import Path

import pytest

from schedocr.core.units import GIB, MIB
from schedocr_bench.memory_check import DeviceWatch
from schedocr_bench.verdict import write_verdict

FAILED = "failed the memory check (memory.json)"


def watch(tmp_path: Path, readings: list[int]) -> DeviceWatch:
    """A watch whose device reads ``readings`` in turn, then stays at the last."""
    values = itertools.chain(readings, itertools.repeat(readings[-1]))
    return DeviceWatch(tmp_path, lambda: next(values), 16 * GIB, read_busy=lambda: 0, every_s=0.001)


def run_through(w: DeviceWatch, samples: int) -> None:
    with w:
        while w.samples < samples:
            time.sleep(0.001)


def test_the_peak_is_seen_between_batches_and_the_run_passes(tmp_path: Path) -> None:
    w = watch(tmp_path, [1 * GIB, 2 * GIB, 7 * GIB, 3 * GIB])
    run_through(w, 5)
    check = w.check(2, 3 * GIB, {"w0": 2 * GIB, "w1": 2 * GIB})
    assert check.baseline_bytes == 1 * GIB and check.device_peak_bytes == 7 * GIB
    assert check.ok and FAILED not in write_verdict(tmp_path)


def test_a_run_over_its_workers_budgets_fails(tmp_path: Path) -> None:
    over = 1 * GIB + 2 * (3 * GIB + 64 * MIB) + 1
    w = watch(tmp_path, [1 * GIB, over, 2 * GIB])
    run_through(w, 3)
    check = w.check(2, 3 * GIB, {})
    assert not check.within_budget and FAILED in write_verdict(tmp_path)


def test_a_run_too_close_to_the_whole_gpu_fails(tmp_path: Path) -> None:
    w = watch(tmp_path, [4 * GIB, 16 * GIB - 256 * MIB])
    run_through(w, 2)
    check = w.check(1, 12 * GIB, {})
    assert check.within_budget and not check.headroom_kept and not check.ok


def test_a_gpu_run_without_a_check_is_not_reported(tmp_path: Path) -> None:
    assert "no memory check" in write_verdict(tmp_path)
    (tmp_path / "config.json").write_text('{"watch_memory": false}')
    assert "no memory check" not in write_verdict(tmp_path)


def test_a_run_breaks_off_on_a_gpu_that_stays_busy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from schedocr_bench import memory_check

    monkeypatch.setattr(memory_check, "FREE_POLL_S", 0.001)
    # NVML's total (1.1 GiB, with the driver's reservation) does not count; processes do
    w = DeviceWatch(tmp_path, lambda: 1126 * MIB, 16 * GIB, read_busy=lambda: 2 * GIB,
                    every_s=0.001, free_wait_s=0.05)  # fmt: skip
    with pytest.raises(memory_check.GpuBusyError, match="2048 MiB"), w:
        pass


def test_a_run_waits_for_the_previous_one_to_free_the_gpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from schedocr_bench import memory_check

    monkeypatch.setattr(memory_check, "FREE_POLL_S", 0.001)
    # the last run's workers going away; one low reading alone is not trusted
    busy = iter([3 * GIB, 900 * MIB, 2 * GIB, 900 * MIB, 800 * MIB])
    w = DeviceWatch(tmp_path, lambda: GIB, 16 * GIB, read_busy=lambda: next(busy),
                    every_s=0.001)  # fmt: skip
    run_through(w, 3)
    check = w.check(1, 4 * GIB, {})
    assert check.busy_at_start_bytes == 800 * MIB and check.ok
    assert FAILED not in write_verdict(tmp_path)


def test_a_hung_nvidia_smi_is_recorded_and_does_not_hold_up_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from schedocr_bench import memory_check

    smi = tmp_path / "bin" / "nvidia-smi"
    smi.parent.mkdir()
    smi.write_text("#!/bin/sh\nsleep 60\n")
    smi.chmod(0o755)
    monkeypatch.setenv("PATH", f"{smi.parent}:/usr/bin:/bin")
    monkeypatch.setattr(memory_check, "SMI_TIMEOUT_S", 0.2)
    started = time.monotonic()
    memory_check._smi(tmp_path / "nvidia-smi.before.txt")
    assert time.monotonic() - started < 5
    assert "did not answer" in (tmp_path / "nvidia-smi.before.txt").read_text()

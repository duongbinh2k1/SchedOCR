"""The after-the-fact memory check of a run (04-experiments §4.1), without a GPU."""

from __future__ import annotations

import itertools
import time
from pathlib import Path

from schedocr.core.units import GIB, MIB
from schedocr_bench.memory_check import DeviceWatch
from schedocr_bench.verdict import problems

FAILED = "failed the memory check (memory.json)"


def watch(tmp_path: Path, readings: list[int]) -> DeviceWatch:
    """A watch whose device reads ``readings`` in turn, then stays at the last."""
    values = itertools.chain(readings, itertools.repeat(readings[-1]))
    return DeviceWatch(tmp_path, lambda: next(values), total_bytes=16 * GIB, every_s=0.001)


def run_through(w: DeviceWatch, samples: int) -> None:
    with w:
        while w.samples < samples:
            time.sleep(0.001)


def test_the_peak_is_seen_between_batches_and_the_run_passes(tmp_path: Path) -> None:
    w = watch(tmp_path, [1 * GIB, 2 * GIB, 7 * GIB, 3 * GIB])
    run_through(w, 5)
    check = w.check(2, 3 * GIB, {"w0": 2 * GIB, "w1": 2 * GIB})
    assert check.baseline_bytes == 1 * GIB and check.device_peak_bytes == 7 * GIB
    assert check.ok and FAILED not in problems(tmp_path)


def test_a_run_over_its_workers_budgets_fails(tmp_path: Path) -> None:
    over = 1 * GIB + 2 * (3 * GIB + 64 * MIB) + 1
    w = watch(tmp_path, [1 * GIB, over, 2 * GIB])
    run_through(w, 3)
    check = w.check(2, 3 * GIB, {})
    assert not check.within_budget and FAILED in problems(tmp_path)


def test_a_run_too_close_to_the_whole_gpu_fails(tmp_path: Path) -> None:
    w = watch(tmp_path, [4 * GIB, 16 * GIB - 256 * MIB])
    run_through(w, 2)
    check = w.check(1, 12 * GIB, {})
    assert check.within_budget and not check.headroom_kept and not check.ok


def test_a_gpu_run_without_a_check_is_not_reported(tmp_path: Path) -> None:
    assert "no memory check" in problems(tmp_path)
    (tmp_path / "config.json").write_text('{"watch_memory": false}')
    assert "no memory check" not in problems(tmp_path)


def test_the_gpu_counts_as_free_by_what_processes_use(tmp_path: Path) -> None:
    w = DeviceWatch(tmp_path, lambda: 1126 * MIB, 16 * GIB, every_s=0.001,
                    read_busy=lambda: 2 * GIB)  # fmt: skip
    run_through(w, 3)
    check = w.check(1, 4 * GIB, {})
    assert check.busy_at_start_bytes == 2 * GIB and not check.free_at_start
    assert FAILED in problems(tmp_path)

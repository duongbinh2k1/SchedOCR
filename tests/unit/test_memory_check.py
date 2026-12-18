"""The after-the-fact memory check of a run (04-experiments §4.1), without a GPU."""

from __future__ import annotations

import itertools
import time
from pathlib import Path

from schedocr.bench.memory_check import DeviceWatch, memory_ok
from schedocr.core.units import GIB, MIB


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
    assert check.ok and memory_ok(tmp_path) is True


def test_a_run_over_its_workers_budgets_fails(tmp_path: Path) -> None:
    over = 1 * GIB + 2 * (3 * GIB + 64 * MIB) + 1
    w = watch(tmp_path, [1 * GIB, over, 2 * GIB])
    run_through(w, 3)
    check = w.check(2, 3 * GIB, {})
    assert not check.within_budget and memory_ok(tmp_path) is False


def test_a_run_too_close_to_the_whole_gpu_fails(tmp_path: Path) -> None:
    w = watch(tmp_path, [4 * GIB, 16 * GIB - 256 * MIB])
    run_through(w, 2)
    check = w.check(1, 12 * GIB, {})
    assert check.within_budget and not check.headroom_kept and not check.ok


def node_check(run: Path, node: str, device: str, baseline: int, peak: int) -> None:
    (run / node).mkdir(parents=True)
    w = DeviceWatch(run / node, lambda: baseline, total_bytes=16 * GIB, device=device)
    w.peak_bytes = peak
    w.baseline_bytes = baseline
    w.check(1, 4 * GIB, {})


def test_nodes_sharing_a_device_are_checked_on_their_sum(tmp_path: Path) -> None:
    # three emulated nodes on one GPU: each sees all three, 12 GiB over its 4 GiB budget
    run = tmp_path / "shared"
    for n in ("n1", "n2", "n3"):
        node_check(run, n, "host/0", baseline=1 * GIB, peak=13 * GIB)
    assert memory_ok(run / "n1") is False  # alone, a node looks over its budget
    assert memory_ok(run) is True
    over = tmp_path / "over"
    for n in ("n1", "n2"):
        node_check(over, n, "host/0", baseline=1 * GIB, peak=10 * GIB)
    assert memory_ok(over) is False


def test_nodes_on_different_devices_are_checked_one_by_one(tmp_path: Path) -> None:
    run = tmp_path / "apart"
    node_check(run, "n1", "a/0", baseline=1 * GIB, peak=4 * GIB)
    node_check(run, "n2", "b/0", baseline=1 * GIB, peak=7 * GIB)  # over its own budget
    assert memory_ok(run) is False


def test_a_run_without_a_check_is_neither(tmp_path: Path) -> None:
    assert memory_ok(tmp_path) is None

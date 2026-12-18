"""The memory check every result goes through (04-experiments §4.1).

A thread samples device memory through the whole run, so the peak is the run's peak and
not one reading after each batch. After the run:

- every worker stayed within its budget: on WSL2 the device reading is device-wide, so
  the check is on the sum, device peak - baseline <= workers x (budget + tolerance); each
  worker's allocator high-water mark is recorded beside it;
- the whole GPU stayed below capacity - headroom.

A run that fails is kept on disk but marked, and ``report`` leaves it out. A dispatcher run
has no check of its own but one per node; nodes on the same device (emulated on one
machine) each see the others' memory too, so they are checked together, on their sum.
"""

from __future__ import annotations

import json
import shutil
import socket
import subprocess
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from types import TracebackType
from typing import Any

from schedocr.runtime.checks import BUDGET_TOLERANCE_BYTES, HEADROOM_BYTES

SAMPLE_EVERY_S = 0.02
MEMORY_FILE = "memory.json"


@dataclass(frozen=True, slots=True)
class MemoryCheck:
    workers: int
    budget_bytes: int  # per worker
    baseline_bytes: int  # device use before the workers started
    device_peak_bytes: int  # highest device use seen during the run
    device_total_bytes: int
    reserved_peak_bytes: Mapping[str, int]  # per worker, from its allocator
    samples: int
    device: str = ""  # host and GPU index: checks on the same device are combined

    @property
    def within_budget(self) -> bool:
        allowed = self.workers * (self.budget_bytes + BUDGET_TOLERANCE_BYTES)
        return self.device_peak_bytes - self.baseline_bytes <= allowed

    @property
    def headroom_kept(self) -> bool:
        return self.device_peak_bytes <= self.device_total_bytes - HEADROOM_BYTES

    @property
    def ok(self) -> bool:
        return self.within_budget and self.headroom_kept

    def as_dict(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "within_budget": self.within_budget,
            "headroom_kept": self.headroom_kept,
            "ok": self.ok,
        }


class DeviceWatch:
    """Samples device memory in a thread while the ``with`` block runs; also keeps
    ``nvidia-smi`` before and after in ``out``."""

    def __init__(
        self,
        out: Path,
        read_used: Callable[[], int],
        total_bytes: int,
        every_s: float = SAMPLE_EVERY_S,
        device: str = "",
    ) -> None:
        self._out = out
        self.device = device
        self._read = read_used
        self.total_bytes = total_bytes
        self._every_s = every_s
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._sample, name="device-watch", daemon=True)
        self.baseline_bytes = 0
        self.peak_bytes = 0
        self.samples = 0

    def __enter__(self) -> DeviceWatch:
        _smi(self._out / "nvidia-smi.before.txt")
        self.baseline_bytes = self.peak_bytes = self._read()
        self._thread.start()
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        self._stop.set()
        self._thread.join()
        _smi(self._out / "nvidia-smi.after.txt")

    def _sample(self) -> None:
        while not self._stop.wait(self._every_s):
            self.peak_bytes = max(self.peak_bytes, self._read())
            self.samples += 1

    def check(
        self, workers: int, budget_bytes: int, reserved_peak_bytes: Mapping[str, int]
    ) -> MemoryCheck:
        result = MemoryCheck(
            workers,
            budget_bytes,
            self.baseline_bytes,
            self.peak_bytes,
            self.total_bytes,
            dict(reserved_peak_bytes),
            self.samples,
            self.device,
        )
        (self._out / MEMORY_FILE).write_text(
            json.dumps(result.as_dict(), indent=2), encoding="utf-8"
        )
        return result


def nvml_watch(out: Path, device_index: int = 0) -> DeviceWatch:
    from schedocr.runtime.checks import gpu_state
    from schedocr.runtime.device import nvml_used

    device = f"{socket.gethostname()}/{device_index}"
    return DeviceWatch(
        out, nvml_used(device_index), gpu_state(device_index).total_bytes, device=device
    )


def memory_ok(run: Path) -> bool | None:
    """The run's memory check, or that of its nodes taken together per device for a
    dispatcher run; None where there is none (a run without a GPU)."""
    path = run / MEMORY_FILE
    if path.exists():
        return bool(json.loads(path.read_text(encoding="utf-8"))["ok"])
    nodes = [_read_check(p) for p in sorted(run.glob(f"*/{MEMORY_FILE}"))]
    if not nodes:
        return None
    by_device: dict[str, list[MemoryCheck]] = {}
    for check in nodes:
        by_device.setdefault(check.device, []).append(check)
    return all(combined(checks).ok for checks in by_device.values())


def combined(checks: Sequence[MemoryCheck]) -> MemoryCheck:
    """Checks taken on one device by processes running side by side, as one check: the
    lowest baseline, the highest peak, every worker's budget. A node killed mid-run left
    no check, so its budget is not counted: stricter, never looser."""
    budgets = {c.budget_bytes for c in checks}
    if len(budgets) != 1:
        raise ValueError(f"nodes with different budgets on one device: {sorted(budgets)}")
    return MemoryCheck(
        workers=sum(c.workers for c in checks),
        budget_bytes=budgets.pop(),
        baseline_bytes=min(c.baseline_bytes for c in checks),
        device_peak_bytes=max(c.device_peak_bytes for c in checks),
        device_total_bytes=checks[0].device_total_bytes,
        reserved_peak_bytes={k: v for c in checks for k, v in c.reserved_peak_bytes.items()},
        samples=sum(c.samples for c in checks),
        device=checks[0].device,
    )


def _read_check(path: Path) -> MemoryCheck:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return MemoryCheck(
        raw["workers"],
        raw["budget_bytes"],
        raw["baseline_bytes"],
        raw["device_peak_bytes"],
        raw["device_total_bytes"],
        raw["reserved_peak_bytes"],
        raw["samples"],
        raw.get("device", ""),
    )


def _smi(path: Path) -> None:
    if shutil.which("nvidia-smi") is None:
        return
    done = subprocess.run(["nvidia-smi"], capture_output=True, text=True, check=False)
    path.write_text(done.stdout + done.stderr, encoding="utf-8")

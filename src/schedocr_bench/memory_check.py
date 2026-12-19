"""The memory check every result goes through (04-experiments §4.1).

Before the run, the GPU must be free (memory used by processes <= BUSY_BYTES, the
driver's reservation apart, as ``env-check`` reads it, two readings in a row): memory still
held by an earlier run, or by another process, would count in the baseline and loosen the
check. A run waits up to FREE_WAIT_S for it, else breaks off (GpuBusyError: CRASHED, run
again) before its server starts; the check records what processes used then and how long
it waited.

A thread then samples device memory through the whole run, so the peak is the run's peak
and not one reading after each batch. After the run:

- every worker stayed within its budget: on WSL2 the device reading is device-wide, so
  the check is on the sum, device peak - baseline <= workers x (budget + tolerance); each
  worker's allocator high-water mark is recorded beside it;
- the whole GPU stayed below capacity - headroom.

A run that fails is kept on disk but marked, and ``report`` leaves it out.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from types import TracebackType
from typing import Any

from schedocr.core.units import MIB
from schedocr.runtime.checks import BUDGET_TOLERANCE_BYTES, BUSY_BYTES, HEADROOM_BYTES

SAMPLE_EVERY_S = 0.02
# Before a run, wait this long at most for the GPU to be free: the previous run's processes
# may still be letting go of device memory (and NVML lags about 1 s on WSL2).
FREE_WAIT_S = 30.0
FREE_POLL_S = 0.5
# A watch that took fewer samples than this share of what its duration allows saw too little
# of the run to bound its peak (the sampler stopped, or was starved).
MIN_SAMPLED_SHARE = 0.25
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
    watched_s: float  # how long the device was watched
    sampler_error: str | None = None  # the sampler stopped on this error
    busy_at_start_bytes: int = 0  # used by processes when the run started (no reservation)
    waited_free_s: float = 0.0  # waited this long for the GPU to be free before the run

    @property
    def sampled(self) -> bool:
        expected = self.watched_s / SAMPLE_EVERY_S
        return self.sampler_error is None and self.samples >= MIN_SAMPLED_SHARE * expected

    @property
    def within_budget(self) -> bool:
        allowed = self.workers * (self.budget_bytes + BUDGET_TOLERANCE_BYTES)
        return self.device_peak_bytes - self.baseline_bytes <= allowed

    @property
    def headroom_kept(self) -> bool:
        return self.device_peak_bytes <= self.device_total_bytes - HEADROOM_BYTES

    @property
    def ok(self) -> bool:
        return self.sampled and self.within_budget and self.headroom_kept

    def as_dict(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "sampled": self.sampled,
            "within_budget": self.within_budget,
            "headroom_kept": self.headroom_kept,
            "ok": self.ok,
        }


class GpuBusyError(RuntimeError):
    pass


class DeviceWatch:
    """Samples device memory in a thread while the ``with`` block runs; also keeps
    ``nvidia-smi`` before and after in ``out``."""

    def __init__(
        self,
        out: Path,
        read_used: Callable[[], int],
        total_bytes: int,
        read_busy: Callable[[], int],
        every_s: float = SAMPLE_EVERY_S,
        free_wait_s: float = FREE_WAIT_S,
    ) -> None:
        """``read_used``: device memory in use (the samples); ``read_busy``: memory used by
        processes, without the driver's reservation (once, at the start)."""
        self._out = out
        self._read = read_used
        self._read_busy = read_busy
        self._free_wait_s = free_wait_s
        self.busy_at_start_bytes = 0
        self.waited_free_s = 0.0  # how long the GPU took to be free
        self.total_bytes = total_bytes
        self._every_s = every_s
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._sample, name="device-watch", daemon=True)
        self.baseline_bytes = 0
        self.peak_bytes = 0
        self.samples = 0
        self.error: str | None = None
        self._started = self._watched_s = 0.0

    def __enter__(self) -> DeviceWatch:
        self._wait_free()
        _smi(self._out / "nvidia-smi.before.txt")
        self.baseline_bytes = self.peak_bytes = self._read()
        self._started = time.monotonic()
        self._thread.start()
        return self

    def _wait_free(self) -> None:
        """Wait until two readings in a row, FREE_POLL_S apart, find the GPU free (a process
        of the previous run still exiting, or NVML lagging, would count in the baseline);
        GpuBusyError after FREE_WAIT_S: the run breaks off before its server starts."""
        since = time.monotonic()
        readings = [self._read_busy()]
        while not (len(readings) >= 2 and max(readings[-2:]) <= BUSY_BYTES):
            if time.monotonic() - since >= self._free_wait_s:
                raise GpuBusyError(
                    f"the GPU is busy: processes use {readings[-1] // MIB} MiB after "
                    f"{self._free_wait_s:.0f} s (at most {BUSY_BYTES // MIB} MiB to start a run)"
                )
            time.sleep(FREE_POLL_S)
            readings.append(self._read_busy())
        self.busy_at_start_bytes = readings[-1]
        self.waited_free_s = time.monotonic() - since

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        self._stop.set()
        self._thread.join()
        self._watched_s = time.monotonic() - self._started
        _smi(self._out / "nvidia-smi.after.txt")

    def _sample(self) -> None:
        try:
            while not self._stop.wait(self._every_s):
                self.peak_bytes = max(self.peak_bytes, self._read())
                self.samples += 1
        except Exception as e:  # the check then fails: the peak is unknown from here on
            self.error = repr(e)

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
            self._watched_s,
            self.error,
            self.busy_at_start_bytes,
            self.waited_free_s,
        )
        (self._out / MEMORY_FILE).write_text(
            json.dumps(result.as_dict(), indent=2), encoding="utf-8"
        )
        return result


def nvml_watch(out: Path, device_index: int = 0) -> DeviceWatch:
    from schedocr.runtime.checks import gpu_state
    from schedocr.runtime.device import nvml_used

    return DeviceWatch(
        out,
        nvml_used(device_index),
        gpu_state(device_index).total_bytes,
        read_busy=lambda: gpu_state(device_index).used_bytes,
    )


SMI_TIMEOUT_S = 30.0  # nvidia-smi is known to hang at times on WSL2


def _smi(path: Path) -> None:
    """``nvidia-smi``'s output, for the record: nothing depends on it, so a hang or a failure
    is written down instead of holding up or breaking the run."""
    if shutil.which("nvidia-smi") is None:
        return
    try:
        done = subprocess.run(
            ["nvidia-smi"], capture_output=True, text=True, check=False, timeout=SMI_TIMEOUT_S
        )
    except (subprocess.TimeoutExpired, OSError) as e:
        path.write_text(f"nvidia-smi did not answer: {e!r}\n", encoding="utf-8")
        return
    path.write_text(done.stdout + done.stderr, encoding="utf-8")

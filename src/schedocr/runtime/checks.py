"""Checks run before experiments (07-environment §7.2)."""

from __future__ import annotations

import time
from dataclasses import dataclass

from schedocr.core.units import MIB
from schedocr.processes import in_new_process

# The GPU must stay this far below capacity, or the Windows driver may spill to system RAM.
HEADROOM_BYTES = 512 * MIB
# Device memory a worker may exceed its budget by (allocator rounding, NVML granularity).
BUDGET_TOLERANCE_BYTES = 64 * MIB
# With more device memory than this in use, the GPU is not considered free.
BUSY_BYTES = 1024 * MIB
FILL_CHUNK_BYTES = 64 * MIB
SETTLE_S = 1.0  # NVML on WSL2 lags allocations by up to this long


@dataclass(frozen=True, slots=True)
class GpuState:
    total_bytes: int
    used_bytes: int  # by processes, as nvidia-smi shows it
    reserved_bytes: int

    @property
    def free_for_experiments(self) -> bool:
        return self.used_bytes <= BUSY_BYTES


def gpu_state(device_index: int = 0) -> GpuState:
    import pynvml

    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)
    # version 1's "used" includes what the driver reserves, a few hundred MiB in recent ones
    info = pynvml.nvmlDeviceGetMemoryInfo(handle, version=pynvml.nvmlMemory_v2)
    return GpuState(int(info.total), int(info.used), int(info.reserved))


@dataclass(frozen=True, slots=True)
class BudgetCheck:
    budget_bytes: int
    limit_bytes: int  # of the allocator
    refused_at_bytes: int | None  # held by the allocator then; None: it never refused
    worker_peak_bytes: int  # device memory above the baseline, once settled
    device_peak_bytes: int
    device_total_bytes: int

    @property
    def refused_at_limit(self) -> bool:
        held = self.refused_at_bytes
        return held is not None and self.limit_bytes - FILL_CHUNK_BYTES <= held <= self.limit_bytes

    @property
    def within_budget(self) -> bool:
        return self.worker_peak_bytes <= self.budget_bytes + BUDGET_TOLERANCE_BYTES

    @property
    def headroom_kept(self) -> bool:
        return self.device_peak_bytes <= self.device_total_bytes - HEADROOM_BYTES

    @property
    def ok(self) -> bool:
        return self.refused_at_limit and self.within_budget and self.headroom_kept


def check_budget(budget_bytes: int, outside_bytes: int, device_index: int = 0) -> BudgetCheck:
    """Fill the allocator until it refuses, in a process that has not imported Paddle yet."""
    return in_new_process(_fill, budget_bytes, outside_bytes, device_index)


def _fill(budget_bytes: int, outside_bytes: int, device_index: int) -> BudgetCheck:
    from schedocr.runtime.budget import BudgetSplit
    from schedocr.runtime.device import nvml_used
    from schedocr.runtime.paddle import PaddleRuntime

    read_used = nvml_used(device_index)
    baseline = read_used()
    split = BudgetSplit(budget_bytes, outside_bytes)
    runtime = PaddleRuntime(device_index, read_used=read_used)
    runtime.configure(split)
    import paddle

    held = []
    refused_at = None
    # up to twice the budget: a working limit refuses well before that
    for _ in range(2 * budget_bytes // FILL_CHUNK_BYTES):
        try:
            chunk = paddle.empty([FILL_CHUNK_BYTES // 4], dtype="float32")
            chunk.fill_(1.0)  # touch it, in case allocation is lazy
            held.append(chunk)
        except MemoryError:
            refused_at = int(paddle.device.cuda.memory_reserved())
            break
    time.sleep(SETTLE_S)
    device_peak = read_used()
    total = gpu_state(device_index).total_bytes
    return BudgetCheck(
        budget_bytes,
        split.allocator_limit_bytes,
        refused_at,
        device_peak - baseline,
        device_peak,
        total,
    )

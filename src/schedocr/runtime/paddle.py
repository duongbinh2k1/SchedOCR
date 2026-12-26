"""Paddle Inference runtime. Paddle reads its allocator limit at import, so ``configure`` does the
import. Memory in use comes from NVML, which also counts what is outside Paddle's allocator."""

from __future__ import annotations

import gc
import os
import sys
from pathlib import Path
from types import ModuleType

from schedocr.config import defaults
from schedocr.core.units import MIB
from schedocr.runtime.base import MemoryStats, runtimes
from schedocr.runtime.budget import BudgetSplit
from schedocr.runtime.device import ReadUsed, nvml_used

LIMIT_FLAG = "FLAGS_gpu_memory_limit_mb"
# After a failed allocation Paddle waits, 10 s by default, for other threads to free memory. A
# worker has none that would.
RETRY_FLAG = "FLAGS_gpu_allocator_retry_time"
CACHE_ENV = "PADDLE_PDX_CACHE_HOME"
SOURCE_CHECK_ENV = "PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"


def paddle_env(budget: BudgetSplit | None, model_dir: Path) -> dict[str, str]:
    """Environment Paddle must see at import time."""
    env = {CACHE_ENV: str(model_dir), SOURCE_CHECK_ENV: "True"}
    if budget is not None:
        env[LIMIT_FLAG] = str(budget.allocator_limit_bytes // MIB)
        env[RETRY_FLAG] = "1"  # ms; Paddle rejects 0
    return env


@runtimes.register("paddle")
class PaddleRuntime:
    name = "paddle"

    def __init__(
        self,
        device_index: int = 0,
        model_dir: Path = defaults.MODEL_DIR,
        read_used: ReadUsed | None = None,
    ) -> None:
        self.model_dir = model_dir
        self._device = f"gpu:{device_index}"
        self._device_index = device_index
        self._read_used = read_used
        self._paddle: ModuleType | None = None
        self._limit: int | None = None
        self._baseline = 0
        self._peak = 0

    @property
    def device(self) -> str:
        return self._device

    def configure(self, budget: BudgetSplit | None) -> None:
        if self._paddle is not None:
            raise RuntimeError("the runtime is already configured")
        if "paddle" in sys.modules:
            raise RuntimeError("Paddle was imported before its budget could be applied")
        os.environ.update(paddle_env(budget, self.model_dir))
        if self._read_used is None:
            self._read_used = nvml_used(self._device_index)
        self._baseline = self._read_used()
        import paddle

        paddle.device.set_device(self._device)
        self._paddle = paddle
        self._limit = None if budget is None else budget.allocator_limit_bytes
        # create the CUDA context now, or the first load pays its time (about 10 s) and memory
        paddle.zeros([1]).numpy()
        self.release()

    def memory_stats(self) -> MemoryStats:
        used = max(0, self._reader()() - self._baseline)
        self._peak = max(self._peak, used)
        reserved = int(self._module().device.cuda.max_memory_reserved(self._device))
        return MemoryStats(used, self._peak, self._limit, reserved)

    def reset_peak(self) -> None:
        self._peak = 0
        self._module().device.cuda.reset_max_memory_reserved(self._device)

    def release(self) -> None:
        gc.collect()  # a closed predictor frees its memory only once collected
        self._module().device.cuda.empty_cache()

    def _module(self) -> ModuleType:
        if self._paddle is None:
            raise RuntimeError("configure() the runtime first")
        return self._paddle

    def _reader(self) -> ReadUsed:
        if self._read_used is None:
            raise RuntimeError("configure() the runtime first")
        return self._read_used

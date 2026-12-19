"""The runtime interface: one inference engine per worker process, enforcing its budget."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from schedocr.core.registry import Registry
from schedocr.runtime.budget import BudgetSplit


@dataclass(frozen=True, slots=True)
class MemoryStats:
    used_bytes: int  # the worker's device memory now
    # highest used_bytes read by a memory_stats() call since the last reset_peak(): in a
    # worker, the reading after each batch
    peak_bytes: int
    limit_bytes: int | None  # the allocator limit in force; None: unlimited
    # the allocator's own high-water mark since the last reset_peak(): exact and per process
    # even where the device reading is device-wide (WSL2), but only what the allocator holds
    reserved_peak_bytes: int = 0


class Runtime(Protocol):
    """Built by the registry as ``factory(device_index=..., model_dir=...)``."""

    name: str

    @property
    def device(self) -> str:
        """The device string the engine uses, e.g. ``gpu:0``."""
        ...

    def configure(self, budget: BudgetSplit | None) -> None:
        """Enforce ``budget`` (None: no limit) and initialise the engine. Called once per
        process, before any model is loaded."""
        ...

    def memory_stats(self) -> MemoryStats: ...

    def reset_peak(self) -> None: ...

    def release(self) -> None:
        """Return cached memory to the device (after an eviction or an OOM)."""
        ...


runtimes: Registry[Runtime] = Registry("runtime")

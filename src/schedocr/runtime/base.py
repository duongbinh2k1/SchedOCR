"""The runtime interface: one inference engine per worker process, enforcing its budget."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from schedocr.core.registry import Registry


@dataclass(frozen=True, slots=True)
class MemoryStats:
    """Device memory as the runtime itself accounts it."""

    allocated_bytes: int  # held by live tensors and weights
    reserved_bytes: int  # held by the allocator (allocated + cached)
    peak_bytes: int  # highest allocated since the last reset_peak()
    limit_bytes: int  # the allocator limit in force


class Runtime(Protocol):
    name: str

    def configure(self, budget_bytes: int, context_bytes: int) -> None:
        """Enforce the worker's budget: at most ``budget_bytes`` on the device, of which
        ``context_bytes`` lie outside the allocator. Called once, before any model."""

    def memory_stats(self) -> MemoryStats: ...

    def reset_peak(self) -> None: ...

    def release(self) -> None:
        """Return cached memory to the device (after an eviction or an OOM)."""

    def handle(self) -> Any:
        """Engine-specific object adapters use to build models (e.g. a device string)."""


runtimes: Registry[Runtime] = Registry("runtime")

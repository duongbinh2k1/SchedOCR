"""How a worker's VRAM budget splits between the runtime's allocator and what lies outside it
(CUDA context, library handles; 02-architecture §2.4)."""

from __future__ import annotations

from dataclasses import dataclass

from schedocr.core.units import MIB

# Memory outside the allocator grows while a worker runs, as kernels load lazily: measured up to
# 39 MiB over the idle context on long runs.
RUN_GROWTH_BYTES = 64 * MIB


def outside_allocator(context_bytes: int) -> int:
    """The idle context measured in the profile, plus its growth while a worker runs."""
    return context_bytes + RUN_GROWTH_BYTES


@dataclass(frozen=True, slots=True)
class BudgetSplit:
    budget_bytes: int
    outside_allocator_bytes: int

    def __post_init__(self) -> None:
        if self.outside_allocator_bytes < 0:
            raise ValueError("outside_allocator_bytes must be >= 0")
        if self.allocator_limit_bytes < MIB:
            raise ValueError(
                f"a budget of {self.budget_bytes} B leaves no room for the allocator after "
                f"{self.outside_allocator_bytes} B outside it"
            )

    @property
    def allocator_limit_bytes(self) -> int:
        return self.budget_bytes - self.outside_allocator_bytes

"""How a worker's VRAM budget splits between what the runtime's allocator may hold and what
lies outside it (CUDA context, library handles), measured once per GPU (02-architecture §2.4)."""

from __future__ import annotations

from dataclasses import dataclass

from schedocr.core.units import MIB

# Device memory outside the allocator grows while a worker runs (kernels loaded lazily on
# first use of each shape, library workspaces): measured up to 39 MiB over the idle context
# on long runs. Kept free of the allocator so the device total stays within the budget.
RUN_GROWTH_BYTES = 64 * MIB


def outside_allocator(context_bytes: int) -> int:
    """What a worker holds outside its allocator while running: the idle context measured in
    the profile plus the growth while running."""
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

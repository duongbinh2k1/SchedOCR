"""How a worker's VRAM budget splits between what the runtime's allocator may hold and what
lies outside it (CUDA context, library handles), measured once per GPU (03-design §2.4)."""

from __future__ import annotations

from dataclasses import dataclass

from schedocr.core.units import MIB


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

"""A fake runtime and adapter, so worker logic is tested without a GPU."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from schedocr.core.contracts import FormulaOutput, TaskInput, TaskOutput
from schedocr.core.errors import OutOfMemory
from schedocr.core.kinds import TaskKind
from schedocr.core.spec import AdapterSpec
from schedocr.models.base import adapters
from schedocr.runtime.base import MemoryStats, Runtime
from schedocr.runtime.budget import BudgetSplit


class FakeRuntime:
    name = "fake"

    def __init__(self) -> None:
        self.used = 0
        self.peak = 0
        self.releases = 0
        self.budget: BudgetSplit | None = None

    @property
    def device(self) -> str:
        return "fake:0"

    def configure(self, budget: BudgetSplit | None) -> None:
        self.budget = budget

    def memory_stats(self) -> MemoryStats:
        self.peak = max(self.peak, self.used)
        limit = None if self.budget is None else self.budget.allocator_limit_bytes
        return MemoryStats(self.used, self.peak, limit)

    def reset_peak(self) -> None:
        self.peak = 0

    def release(self) -> None:
        self.releases += 1


@adapters.register("fake-formula")
class FakeFormula:
    """Weights of ``weights`` bytes; a batch larger than ``fits`` runs out of memory."""

    kind = TaskKind.FORMULA
    runtime = "fake"

    def __init__(self, options: Mapping[str, Any]) -> None:
        self._weights = int(options.get("weights", 100))
        self._fits = int(options.get("fits", 4))
        self._runtime: FakeRuntime | None = None

    @property
    def spec(self) -> AdapterSpec:
        return AdapterSpec(max_batch=8, autoregressive=True)

    def load(self, runtime: Runtime) -> None:
        assert isinstance(runtime, FakeRuntime)
        self._runtime = runtime
        runtime.used += self._weights

    def unload(self) -> None:
        assert self._runtime is not None
        self._runtime.used -= self._weights
        self._runtime = None

    def run(self, inputs: Sequence[TaskInput]) -> list[TaskOutput]:
        if len(inputs) > self._fits:
            raise OutOfMemory(f"{len(inputs)} > {self._fits}")
        return [
            FormulaOutput("x" * i.image.shape[1], output_tokens=i.image.shape[1]) for i in inputs
        ]

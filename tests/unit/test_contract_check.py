"""The contract checks' memory rule, on a fake runtime (the suite itself runs on a GPU)."""

from __future__ import annotations

import numpy as np
import pytest

import fakes
from schedocr.core.contracts import TaskInput
from schedocr.core.ids import JobId, PageId, TaskId
from schedocr.core.jobs import Task
from schedocr.core.kinds import TaskKind
from schedocr.core.units import MIB
from schedocr.models.contract import check_adapter
from schedocr.runtime.base import MemoryStats
from schedocr.runtime.budget import BudgetSplit

CONTEXT = 200 * MIB


class DeviceReadingRuntime(fakes.FakeRuntime):
    """The device reading holds the context; the allocator's peak is ``reserved``."""

    def __init__(self, reserved: int) -> None:
        super().__init__()
        self.reserved = reserved

    def memory_stats(self) -> MemoryStats:
        stats = super().memory_stats()
        limit = stats.limit_bytes
        return MemoryStats(stats.used_bytes, CONTEXT + stats.peak_bytes, limit, self.reserved)


@pytest.mark.parametrize(("reserved_mib", "fails"), [(990, False), (1100, True)])
def test_the_allocator_peak_is_checked_against_the_allocator_limit(
    reserved_mib: int, fails: bool
) -> None:
    runtime = DeviceReadingRuntime(reserved_mib * MIB)
    runtime.configure(BudgetSplit(1000 * MIB + CONTEXT, CONTEXT))  # limit: 1000 MiB
    task = Task(TaskId(1), TaskKind.FORMULA, PageId("p"), JobId("j"), 8, 8)
    adapter = fakes.FakeFormula({"weights": 900 * MIB})  # device reading 1100 MiB > limit
    problems = check_adapter(adapter, runtime, [TaskInput(task, np.zeros((8, 8, 3), np.uint8))])
    assert any("allocator peak" in p for p in problems) is fails

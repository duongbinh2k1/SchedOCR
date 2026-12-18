"""Kinds of dead workers covered by live ones and given back on restart, without a planner."""

from __future__ import annotations

import pytest

from schedocr.core.errors import ConfigError
from schedocr.core.ids import WorkerId
from schedocr.core.kinds import TaskKind
from schedocr.planner.coverage import Coverage
from schedocr.planner.planner import WorkerSpec
from schedocr.planner.state import WorkerState

L, D, R, F, T = (TaskKind.LAYOUT, TaskKind.TEXT_DET, TaskKind.TEXT_REC, TaskKind.FORMULA,
                 TaskKind.TABLE)  # fmt: skip
ALL = frozenset(TaskKind)
A, B, C = WorkerId("a"), WorkerId("b"), WorkerId("c")


def workers(**kinds: frozenset[TaskKind]) -> dict[WorkerId, WorkerState]:
    return {WorkerId(w): WorkerState(WorkerId(w), 1000, 0, k) for w, k in kinds.items()}


def apply(ws: dict[WorkerId, WorkerState], placement: dict[WorkerId, frozenset[TaskKind]]) -> None:
    for w, k in placement.items():
        ws[w].kinds = k


def test_a_dead_worker_s_kinds_go_to_the_least_loaded_and_come_back() -> None:
    ws = workers(a=frozenset({F, T}), b=frozenset({L, D}), c=frozenset({L, D, R}))
    cov = Coverage(ALL)
    assert cov.cover(ws) == {}  # every kind is live
    ws[A].alive = False
    placement = cov.cover(ws)
    assert placement == {B: frozenset({L, D, F, T})}  # b runs fewer kinds than c
    apply(ws, placement)
    ws[A].alive = True
    assert cov.restarted(A, ws) == {B: frozenset({L, D})}


def test_two_deaths_in_a_row_give_each_worker_back_its_own() -> None:
    ws = workers(a=frozenset({F}), b=frozenset({T}), c=frozenset({L, D, R}))
    cov = Coverage(ALL)
    ws[A].alive = False
    apply(ws, cov.cover(ws))  # formula -> b (fewest kinds)
    assert ws[B].kinds == {T, F}
    ws[B].alive = False
    apply(ws, cov.cover(ws))  # b's table and formula -> c
    assert ws[C].kinds == {L, D, R, T, F}
    ws[A].alive = True
    apply(ws, cov.restarted(A, ws))
    assert ws[C].kinds == {L, D, R, T} and ws[A].kinds == {F}
    ws[B].alive = True
    apply(ws, cov.restarted(B, ws))
    assert ws[C].kinds == {L, D, R}


def test_with_no_live_worker_nothing_moves() -> None:
    ws = workers(a=ALL)
    ws[A].alive = False
    assert Coverage(ALL).cover(ws) == {}


@pytest.mark.parametrize("overhead", [-1, 1000, 2000])
def test_a_worker_s_overhead_must_fit_its_budget(overhead: int) -> None:
    with pytest.raises(ConfigError):
        WorkerSpec(A, 1000, overhead)

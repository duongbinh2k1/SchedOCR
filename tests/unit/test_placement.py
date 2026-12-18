"""Placement of kinds on workers (03-design §3.10)."""

from __future__ import annotations

from dataclasses import replace

from schedocr.core.ids import WorkerId
from schedocr.core.kinds import TaskKind
from schedocr.planner.placement import (
    CHANGE_EVERY_NS,
    Auto,
    FixedSplit,
    PlacementView,
    Shared,
    busiest,
    target,
)

L, D, R, T, F = (TaskKind.LAYOUT, TaskKind.TEXT_DET, TaskKind.TEXT_REC, TaskKind.TABLE,
                 TaskKind.FORMULA)  # fmt: skip
ALL = frozenset(TaskKind)
W0, W1 = WorkerId("w0"), WorkerId("w1")
S = 1_000_000_000


def view(demand: dict[TaskKind, float], now: int = 0, **kw: object) -> PlacementView:
    base = PlacementView(
        now_ns=now,
        current={W0: ALL, W1: ALL},
        kinds=ALL,
        head_kinds=frozenset({L, D}),
        autoregressive=frozenset({F, T}),
        long_batch=frozenset({F}),
        measured=ALL,
        has_work=frozenset(k for k, d in demand.items() if d),
        demand_ns=demand,
        fits={W0: ALL, W1: ALL},
    )
    return replace(base, **kw)  # type: ignore[arg-type]


def test_shared_and_fixed_split() -> None:
    v = view({})
    assert Shared().initial(v) == {W0: ALL, W1: ALL}
    assert FixedSplit().initial(v) == {W0: frozenset({F, T}), W1: frozenset({L, D, R})}


def test_the_target_keeps_long_batches_away_from_head_kinds() -> None:
    a = target(view({F: 40 * S, R: 10 * S, L: 2 * S, D: 3 * S, T: 1 * S}))
    formula_worker = next(w for w, k in a.items() if F in k)
    assert not a[formula_worker] & {L, D}
    assert all(any(k in kinds for kinds in a.values()) for k in ALL)  # every kind placed


def test_a_heavy_head_kind_leaves_a_worker_to_the_long_batches() -> None:
    # layout alone is more than a fair share; it must not take both workers, or formula
    # would have to share one with it
    a = target(view({L: 30 * S, F: 10 * S, D: 1 * S}))
    formula_worker = next(w for w, k in a.items() if F in k)
    assert not a[formula_worker] & {L, D}


def test_a_kind_heavier_than_a_fair_share_gets_two_workers() -> None:
    a = target(view({R: 40 * S, L: 1 * S, D: 1 * S}, long_batch=frozenset()))
    assert R in a[W0] and R in a[W1]
    assert busiest(a, view({R: 40 * S, L: 1 * S, D: 1 * S})) <= 21 * S


def test_auto_waits_until_kinds_are_measured_or_a_long_batch_kind_has_work() -> None:
    auto = Auto()
    assert auto.update(view({L: S}, measured=frozenset({L}), long_batch=frozenset())) is None
    placed = auto.update(view({L: S, F: 10 * S}, measured=frozenset({L})))
    assert placed is not None and not any(F in k and k & {L, D} for k in placed.values())


def test_auto_changes_one_kind_at_a_time_and_only_when_it_pays() -> None:
    auto = Auto()
    demand = {F: 10 * S, L: 1 * S, D: 1 * S, R: 1 * S, T: 0.1 * S}
    first = auto.update(view(demand))
    assert first is not None
    # too soon for another change
    assert auto.update(view(demand, now=1 * S, current=first)) is None
    # demand shifts to text recognition; a change later must cut the busiest load by 20 %
    shifted = {F: 1 * S, L: 1 * S, D: 1 * S, R: 30 * S, T: 0.1 * S}
    later = auto.update(view(shifted, now=CHANGE_EVERY_NS + 1, current=first))
    if later is not None:
        changed = [w for w in later if later[w] != first[w]]
        assert len(changed) == 1
        diff = later[changed[0]] ^ first[changed[0]]
        assert len(diff) == 1
        assert busiest(later, view(shifted)) <= 0.8 * busiest(first, view(shifted))


def test_one_worker_is_never_placed() -> None:
    v = view({F: S}, current={W0: ALL}, fits={W0: ALL})
    assert Auto().update(v) is None


def test_two_long_batch_kinds_leave_a_worker_to_the_head_kinds() -> None:
    v = view({F: 20 * S, T: 10 * S, L: 1 * S, D: 1 * S, R: 1 * S}, long_batch=frozenset({F, T}))
    a = target(v)
    assert any(not k & {F, T} and {L, D} <= k for k in a.values())


def workers(n: int) -> dict[WorkerId, frozenset[TaskKind]]:
    return {WorkerId(f"w{i}"): ALL for i in range(n)}


def test_with_three_or_four_workers_a_heavy_formula_load_gets_several() -> None:
    demand: dict[TaskKind, float] = {F: 60 * S, R: 8 * S, L: 2 * S, D: 2 * S, T: 2 * S}
    for n in (3, 4):
        v = view(demand, current=workers(n), fits=workers(n))
        fixed = FixedSplit().initial(v)
        assert sum(F in k for k in fixed.values()) == 1  # the fixed split: one decoder worker
        a = target(v)
        formula_workers = [w for w, k in a.items() if F in k]
        assert len(formula_workers) >= 2
        # some worker still runs the head kinds, away from the long formula batches
        assert any({L, D} <= k and F not in k for k in a.values())
        assert all(any(k in kinds for kinds in a.values()) for k in ALL)
        assert busiest(a, v) < busiest(fixed, v)

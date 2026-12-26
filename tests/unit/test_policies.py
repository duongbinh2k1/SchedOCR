"""The full planner's policies on their own (03-design §3.4-3.7)."""

from __future__ import annotations

import pytest

from helpers import job, profile
from schedocr.core.ids import JobId, PageId, TaskId, WorkerId
from schedocr.core.jobs import Task
from schedocr.core.kinds import ModelKey, TaskKind
from schedocr.core.profile import ProfileSet
from schedocr.planner.policies import (
    BASELINES,
    MAX_INPUT_OOMS,
    BasicOom,
    Edf,
    Fifo,
    FixedBatch,
    Lookahead,
    Lru,
    MemoryAwareBatch,
    RecoverOom,
    resolve_switches,
)
from schedocr.planner.state import WorkerState

L, D, R, F = TaskKind.LAYOUT, TaskKind.TEXT_DET, TaskKind.TEXT_REC, TaskKind.FORMULA
REC = ModelKey(R, "m")
# activation = 10 + 2 x n + 0.5 x padded px (helpers.profile); no resize
PROFILES = ProfileSet("t", 0, [profile(R, "m", max_batch=4), profile(F, "m", max_batch=8)])


def task(i: int, width: int = 10, height: int = 10) -> Task:
    return Task(TaskId(i), R, PageId("p"), JobId("j"), width, height)


def test_edf_orders_by_deadline_then_arrival() -> None:
    edf = Edf()
    short, long = job("short", pages=1, arrival_ns=5), job("long", pages=40, arrival_ns=0)
    assert edf.key(task(1), short, short.pages[0]) < edf.key(task(2), long, long.pages[0])


def test_edf_prefers_a_resident_model_only_within_one_load() -> None:
    edf = Edf()
    heads = {L: (100,), R: (150,), F: (400,)}
    assert edf.choose(heads, {L: 80, R: 0, F: 0}) is R  # 150 <= 100 + 80
    assert edf.choose(heads, {L: 50, R: 0, F: 0}) is R  # due exactly at the horizon
    assert edf.choose(heads, {L: 20, R: 0, F: 0}) is L  # waiting for R costs more than a load
    assert edf.choose(heads, {L: 0, R: 0, F: 0}) is L


def test_memory_aware_batches_take_similar_sizes_that_fit() -> None:
    batching = MemoryAwareBatch(PROFILES)
    oom = BasicOom()
    head = task(1, 10, 10)
    small, big, small2 = task(2, 11, 10), task(3, 100, 100), task(4, 9, 10)
    # big is in the window but far in size: the head's similar mates are chosen first
    batch = batching.select(REC, [head, big, small, small2], room=100_000, oom=oom)
    assert [t.task_id for t in batch] == [1, 2, 4, 3]
    # padded to big's 100 x 100, four inputs need 20 018 bytes: big is left out
    batch = batching.select(REC, [head, big, small, small2], room=10_000, oom=oom)
    assert [t.task_id for t in batch] == [1, 2, 4]
    # a tight room keeps the batch small: 3 x 11 x 10 px padded = 330 px -> 10 + 6 + 165
    batch = batching.select(REC, [head, big, small, small2], room=181, oom=oom)
    assert [t.task_id for t in batch] == [1, 2, 4]
    assert batching.select(REC, [big], room=1000, oom=oom) == []  # 10 + 2 + 5000 > 1000


def test_recover_oom_shrinks_then_regrows_the_batch_below_the_failure() -> None:
    oom = RecoverOom(PROFILES)
    oom.batch_failed(REC, [task(i) for i in range(4)], room=1000, most_room=1000)
    assert oom.cap(REC) == 2
    oom.batch_done(REC, 1)
    assert oom.cap(REC) == 2  # a smaller batch says nothing about the cap
    oom.batch_done(REC, 2)
    oom.batch_done(REC, 3)
    oom.batch_done(REC, 3)
    assert oom.cap(REC) == 3  # 4 failed: never again


def test_a_failed_batch_scales_the_activation_estimate() -> None:
    oom = RecoverOom(PROFILES)
    batch = [task(i) for i in range(4)]  # estimate 10 + 8 + 0.5 x 400 = 218 bytes
    oom.batch_failed(REC, batch, room=1000, most_room=1000)
    assert oom.scale(REC) == 2.0  # one failure at most doubles it
    oom.batch_failed(REC, batch, room=1000, most_room=1000)
    assert oom.scale(REC) == 4.0
    oom.batch_failed(REC, batch, room=1000, most_room=1000)
    assert oom.scale(REC) == pytest.approx(1.1 * 1000 / 218)  # enough not to choose it again
    # the same batch is no longer expected to fit that room
    learned = RecoverOom(PROFILES, scales=dict(oom.scales))  # the scale alone, no cap
    assert len(MemoryAwareBatch(PROFILES).select(REC, batch, room=1000, oom=learned)) < 4


def test_an_input_failing_alone_gets_a_growing_floor_then_fails() -> None:
    oom = RecoverOom(PROFILES)
    t = TaskId(7)
    assert not oom.input_failed(t, room=400, most_room=1000)
    assert oom.floor(t) == 400
    assert not oom.input_failed(t, room=300, most_room=1000)
    assert oom.floor(t) == 500  # 400 x 1.25
    assert not oom.input_failed(t, room=900, most_room=1000)
    assert oom.floor(t) == 900
    assert not oom.input_failed(t, room=900, most_room=1000)
    assert oom.floor(t) == 999  # 1125, capped below an empty worker's room
    assert not oom.input_failed(t, room=1000, most_room=1000)  # maybe transient: once more
    assert oom.floor(t) == 999
    assert oom.input_failed(t, room=1000, most_room=1000)  # failed twice with all it can get
    assert BasicOom().input_failed(t, room=10, most_room=1000)


def test_an_input_that_keeps_failing_alone_fails_its_job_after_a_bound() -> None:
    oom = RecoverOom(PROFILES)
    t = TaskId(8)
    results = [oom.input_failed(t, room=100, most_room=1000) for _ in range(MAX_INPUT_OOMS)]
    assert results == [False] * (MAX_INPUT_OOMS - 1) + [True]


def test_a_floored_input_runs_alone_and_only_with_more_room() -> None:
    batching = MemoryAwareBatch(PROFILES)
    oom = RecoverOom(PROFILES)
    oom.input_failed(TaskId(1), room=500, most_room=1000)
    assert batching.select(REC, [task(1), task(2)], room=500, oom=oom) == []
    assert [t.task_id for t in batching.select(REC, [task(1), task(2)], 600, oom)] == [1]
    assert [t.task_id for t in batching.select(REC, [task(2), task(1)], 600, oom)] == [2]


def test_lookahead_evicts_the_model_needed_last() -> None:
    w = WorkerState(WorkerId("w0"), 1000, 0, frozenset(TaskKind))
    layout, det, formula, rec = (ModelKey(k, "m") for k in (L, D, F, R))
    w.resident = {layout: 100, det: 100, formula: 300}
    uses = {layout: (5,), det: (9,), formula: (7,)}
    victim = Lookahead().victim(w, rec, uses.get)
    assert victim == det
    assert Lookahead().victim(w, rec, lambda m: None if m == det else (1,)) == det


def test_lookahead_evicts_the_larger_model_of_two_needed_at_once() -> None:
    w = WorkerState(WorkerId("w0"), 1000, 0, frozenset(TaskKind))
    layout, det, formula, rec = (ModelKey(k, "m") for k in (L, D, F, R))
    w.resident = {formula: 300, layout: 100, det: 200}
    assert Lookahead().victim(w, rec, lambda m: (5,)) == formula
    assert Lookahead().victim(w, rec, lambda m: None) == formula
    w.resident = {layout: 300, det: 100, formula: 200}
    assert Lookahead().victim(w, rec, lambda m: (5,)) == layout


def test_lru_evicts_the_least_recently_used_model_but_the_one_to_load() -> None:
    w = WorkerState(WorkerId("w0"), 1000, 0, frozenset(TaskKind))
    layout, det, formula = (ModelKey(k, "m") for k in (L, D, F))
    w.resident = {layout: 100, det: 100, formula: 300}
    w.last_used_ns = {layout: 50, det: 20, formula: 90}
    assert Lru().victim(w, formula, lambda m: None) == det
    assert Lru().victim(w, det, lambda m: None) == layout  # never the model to keep
    w.last_used_ns.pop(formula)  # loaded, never run yet: the least recent
    assert Lru().victim(w, det, lambda m: None) == formula
    w.resident = {det: 100}
    assert Lru().victim(w, det, lambda m: None) is None


def test_fifo_runs_the_earliest_head_whatever_its_model_costs_to_load() -> None:
    heads = {L: (100,), R: (150,), F: (400,)}
    assert Fifo().choose(heads, {L: 80, R: 0, F: 0}) is L  # edf would run R (resident)
    assert Edf().choose(heads, {L: 80, R: 0, F: 0}) is R


def test_recover_oom_forgets_finished_tasks() -> None:
    oom = RecoverOom(PROFILES)
    oom.input_failed(TaskId(1), 100, 1000)
    assert oom.floor(TaskId(1)) == 100
    oom.forget([TaskId(1)])
    assert oom.floor(TaskId(1)) == 0 and not oom.failures


def test_fixed_batches_run_an_input_with_a_floor_alone() -> None:
    # as memory-aware batching does (§3.5): a failure of its batch would teach the model's cap
    # and scale, not the input's floor
    p = profile()
    profiles = ProfileSet("g", 0, [p])
    oom = RecoverOom(profiles)
    tasks = [Task(TaskId(i), TaskKind.TEXT_REC, PageId("p"), JobId("j"), 10, 10) for i in range(3)]
    oom.input_failed(TaskId(1), room=500, most_room=900)  # task 1: floor 500
    for room in (300, 600):
        assert [t.task_id for t in FixedBatch(profiles).select(p.model, tasks, room, oom)] == [0, 2]
    assert [t.task_id for t in FixedBatch(profiles).select(p.model, tasks[1:], 600, oom)] == [1]


@pytest.mark.parametrize("make", [BasicOom, lambda: RecoverOom(PROFILES)])
def test_a_large_batch_failing_after_a_small_one_does_not_raise_the_cap(make: object) -> None:
    # two workers: a batch of 2 fails, then a batch of 8 sent before it; with less than the
    # most room, so that no ceiling holds the cap down
    oom = make()  # type: ignore[operator]
    oom.batch_failed(REC, [task(i) for i in range(2)], room=500, most_room=1000)
    oom.batch_failed(REC, [task(i) for i in range(8)], room=500, most_room=1000)
    assert oom.cap(REC) == 1


@pytest.mark.parametrize("item", ["order=edfx", "speed=fast", "order="])
def test_an_unknown_switch_or_value_is_refused_before_a_run(item: str) -> None:
    with pytest.raises(ValueError, match=item):
        resolve_switches("P", [item])


def test_overrides_replace_the_preset_switches() -> None:
    assert resolve_switches("B0", ["order=edf"]) == {**BASELINES["B0"], "order": "edf"}


def test_a_batch_failing_with_less_than_the_most_room_sets_no_ceiling() -> None:
    oom = RecoverOom(PROFILES)  # the model's largest batch: 4
    batch = [task(i) for i in range(4)]
    oom.batch_failed(REC, batch, room=500, most_room=1000)  # other models held the rest
    assert oom.cap(REC) == 2 and REC not in oom.ceilings
    for _ in range(2):
        oom.batch_done(REC, oom.cap(REC) or 0)
    assert oom.cap(REC) == 4  # back to the size that failed with too little room
    oom.batch_failed(REC, batch, room=1000, most_room=1000)  # with all the room: a ceiling
    assert oom.ceilings[REC] == 3


def test_memory_aware_mates_come_from_four_batches_worth_of_the_queue() -> None:
    # the head's like is the 9th task: within 4 batches of 4, not within one
    queue = [task(0, 100, 100), *(task(i, 10, 10) for i in range(1, 8)), task(8, 100, 100)]
    batching = MemoryAwareBatch(PROFILES)
    window = queue[: batching.window(REC, None)]
    chosen = batching.select(REC, window, room=10**9, oom=BasicOom())
    assert 8 in [t.task_id for t in chosen]


def test_a_memory_aware_batch_is_at_most_the_model_s_largest() -> None:
    queue = [task(i) for i in range(12)]
    batching = MemoryAwareBatch(PROFILES)  # the model's largest batch: 4
    assert len(batching.select(REC, queue, room=10**9, oom=BasicOom())) == 4
    capped = RecoverOom(PROFILES, caps={REC: 3})
    assert len(batching.select(REC, queue, room=10**9, oom=capped)) == 3


def test_what_oom_recovery_has_learned_is_not_unlearned_by_a_milder_failure() -> None:
    oom = RecoverOom(PROFILES)
    oom.batch_failed(REC, [task(i) for i in range(2)], room=1000, most_room=1000)
    scale, ceiling = oom.scale(REC), oom.ceilings[REC]
    assert scale == 2.0 and ceiling == 1
    # a larger batch sent before that, on another worker, fails with little room
    oom.batch_failed(REC, [task(i) for i in range(4)], room=10, most_room=10)
    assert oom.scale(REC) == scale and oom.ceilings[REC] == ceiling

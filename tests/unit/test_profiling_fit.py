from __future__ import annotations

import pytest

from schedocr.profiling.fit import fit_cost, pick_max_batch


def test_an_exact_linear_cost_is_recovered() -> None:
    n = [1, 2, 4, 8, 1, 4]
    px = [100, 200, 400, 800, 300, 900]
    out = [10, 20, 5, 40, 0, 30]
    cost = [5 + 2 * a + 0.5 * b + 3 * c for a, b, c in zip(n, px, out, strict=True)]
    fit = fit_cost(n, px, out, cost, use_out=True)
    assert (fit.base, fit.per_item, fit.per_px, fit.per_out) == pytest.approx((5, 2, 0.5, 3))
    assert fit.r2 == pytest.approx(1.0) and fit.rel_err == pytest.approx(0.0, abs=1e-9)
    assert fit(2, 100, 1) == pytest.approx(5 + 4 + 50 + 3)


def test_coefficients_are_never_negative() -> None:
    fit = fit_cost([1, 2, 3, 4], [10, 10, 10, 10], [0, 0, 0, 0], [10, 8, 6, 4], use_out=False)
    assert min(fit.base, fit.per_item, fit.per_px, fit.per_out) >= 0
    with pytest.raises(ValueError):
        fit_cost([], [], [], [], use_out=False)
    with pytest.raises(ValueError):
        fit_cost([1], [1], [0], [0], use_out=False)


def test_one_huge_outlier_does_not_decide_the_fit() -> None:
    n = [1, 2, 4, 8, 16, 32]
    cost = [20 + 2 * k for k in n]
    cost[-1] *= 3  # the largest batch is three times slower than the trend
    fit = fit_cost(n, [0] * 6, [0] * 6, cost, use_out=False)
    assert fit.base == pytest.approx(20, rel=0.15) and fit.rel_err < 0.1


def test_the_batch_stops_growing_when_throughput_stops_rising() -> None:
    from schedocr.profiling.fit import CostFit

    # 100 ns fixed + 10 ns per item: doubling pays off until the fixed cost is spread thin
    # (128 → 256 gains 4 %, below the 5 % bar)
    shared = CostFit(base=100, per_item=10, per_px=0, per_out=0, r2=1, rel_err=0)
    assert pick_max_batch(shared, [1, 2, 4, 8, 16, 32, 64, 128, 256], 0, 0) == 128
    # nothing shared: no size beats 1
    alone = CostFit(base=0, per_item=10, per_px=1, per_out=0, r2=1, rel_err=0)
    assert pick_max_batch(alone, [1, 2, 4], 100, 0) == 1
    # decoding steps are shared by the batch, so long outputs favour batching
    decode = CostFit(base=0, per_item=10, per_px=0, per_out=5, r2=1, rel_err=0)
    assert pick_max_batch(decode, [1, 2, 4, 8], 0, 100) == 8
    with pytest.raises(ValueError):
        pick_max_batch(alone, [], 0, 0)


def test_batches_take_similar_inputs_across_the_size_range() -> None:
    from schedocr.core.ids import JobId, PageId, TaskId
    from schedocr.core.jobs import Task
    from schedocr.core.kinds import TaskKind
    from schedocr.profiling.inputs import batches

    tasks = [
        Task(TaskId(i), TaskKind.FORMULA, PageId("p"), JobId("j"), 0, 10 * i, 10)
        for i in range(1, 11)
    ]
    out = batches(tasks, sizes=[1, 4, 32], total=9)
    assert [len(b) for b in out] == [1, 1, 1, 4, 4, 4]  # no batch of 32 from 10 tasks
    assert [t.width for t in out[0]] == [10] and [t.width for t in out[2]] == [100]
    assert [t.width for t in out[3]] == [10, 20, 30, 40]

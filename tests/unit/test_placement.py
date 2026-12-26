"""Placement of kinds on workers (03-design §3.10)."""

from __future__ import annotations

from schedocr.core.ids import WorkerId
from schedocr.core.kinds import TaskKind
from schedocr.planner.placement import FixedSplit, PlacementView, Shared

L, D, R, T, F = (TaskKind.LAYOUT, TaskKind.TEXT_DET, TaskKind.TEXT_REC, TaskKind.TABLE,
                 TaskKind.FORMULA)  # fmt: skip
ALL = frozenset(TaskKind)


def view(n: int) -> PlacementView:
    workers = frozenset(WorkerId(f"w{i}") for i in range(n))
    return PlacementView(
        workers=workers,
        kinds=ALL,
        head_kinds=frozenset({L, D}),
        autoregressive=frozenset({F, T}),
    )


def test_shared_gives_every_worker_every_kind() -> None:
    assert Shared().initial(view(2)) == {WorkerId("w0"): ALL, WorkerId("w1"): ALL}


def test_fixed_split_gives_the_decoders_one_worker() -> None:
    assert FixedSplit().initial(view(1)) == {WorkerId("w0"): ALL}
    a = FixedSplit().initial(view(3))
    assert a[WorkerId("w0")] == frozenset({F, T})
    assert a[WorkerId("w1")] == a[WorkerId("w2")] == frozenset({L, D, R})


def test_fixed_split_without_decoders_shares_everything() -> None:
    v = view(2)
    v = PlacementView(v.workers, v.kinds, v.head_kinds, frozenset())
    assert FixedSplit().initial(v) == Shared().initial(v)


def test_a_decoder_every_page_starts_with_is_not_set_apart() -> None:
    # a worker of its own would have each page's first step wait behind the other decoders
    v = PlacementView(view(2).workers, ALL, frozenset({L, D}), frozenset({L, F}))
    assert FixedSplit().initial(v) == {WorkerId("w0"): frozenset({F}), WorkerId("w1"): ALL - {F}}

from __future__ import annotations

import pytest

from schedocr.core.ids import JobId, PageId
from schedocr.core.jobs import Job, Page, deadline_ns
from schedocr.core.kinds import ModelKey, TaskKind
from schedocr.core.units import GIB, NS_PER_S, gib_to_bytes, seconds_to_ns


def test_units_round_trip() -> None:
    assert seconds_to_ns(1.5) == 1_500_000_000
    assert gib_to_bytes(4) == 4 * GIB == 4 * 1024**3


def test_deadline_is_arrival_plus_ten_seconds_plus_five_per_page() -> None:
    assert deadline_ns(0, 1) == 15 * NS_PER_S
    assert deadline_ns(2 * NS_PER_S, 4) == 32 * NS_PER_S
    with pytest.raises(ValueError):
        deadline_ns(0, 0)


def _page(job: str, i: int) -> Page:
    return Page(PageId(f"{job}-p{i}"), JobId(job), i, 1000, 1400)


def test_a_job_gets_its_deadline_and_owns_its_pages() -> None:
    job = Job.arrive(JobId("j1"), (_page("j1", 0), _page("j1", 1)), arrival_ns=NS_PER_S)
    assert job.deadline_ns == NS_PER_S + 20 * NS_PER_S
    with pytest.raises(ValueError):
        Job.arrive(JobId("j2"), (_page("j1", 0),), arrival_ns=0)
    with pytest.raises(ValueError):
        Job.arrive(JobId("j3"), (), arrival_ns=0)


def test_model_keys_parse_and_print() -> None:
    key = ModelKey.parse("formula/pp-formulanet-plus-l")
    assert key == ModelKey(TaskKind.FORMULA, "pp-formulanet-plus-l")
    assert str(key) == "formula/pp-formulanet-plus-l"
    with pytest.raises(ValueError):
        ModelKey.parse("formula")

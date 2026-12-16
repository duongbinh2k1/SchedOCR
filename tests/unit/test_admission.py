"""Admission control (03-design §3.9)."""

from __future__ import annotations

from helpers import job
from schedocr.planner.admission import AdmissionView, AdmitAll, Horizon, RejectLate

S = 1_000_000_000


def view(ahead: int, queued: int | None = None, page_s: float | None = 2.0) -> AdmissionView:
    j = job("new", pages=2, arrival_ns=0)  # deadline 10 + 2 x 5 = 20 s
    return AdmissionView(
        now_ns=0,
        job=j,
        page_gpu_ns=None if page_s is None else page_s * S,
        pages_ahead=ahead,
        pages_queued=ahead if queued is None else queued,
        workers=1,
    )


def test_nothing_is_rejected_before_anything_is_measured() -> None:
    assert RejectLate().reject(view(ahead=100, page_s=None)) is None
    assert Horizon().reject(view(ahead=1000, page_s=None)) is None


def test_a_job_late_behind_queued_work_is_rejected() -> None:
    assert RejectLate().reject(view(ahead=8)) is None  # (8 + 2) x 2 s = 20 s: on time
    reason = RejectLate().reject(view(ahead=9))
    assert reason is not None and "late" in reason
    # alone on the node it is admitted, late or not
    assert RejectLate().reject(view(ahead=0, page_s=50.0)) is None
    assert AdmitAll().reject(view(ahead=10_000)) is None


def test_the_horizon_bounds_queued_work() -> None:
    assert Horizon(horizon_ns=100 * S).reject(view(ahead=0, queued=50)) is None
    assert Horizon(horizon_ns=100 * S).reject(view(ahead=0, queued=51)) is not None

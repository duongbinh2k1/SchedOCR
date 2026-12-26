"""The relations between a node's time limits: each failure must have been dealt with before a
wider limit takes it for something else."""

from __future__ import annotations

import math

from schedocr import timeouts as t
from schedocr.node.assembly import TRIES
from schedocr.node.images import READ_THREADS
from schedocr.pages import PDF_PROCESSES


def test_a_hung_page_fails_its_job_before_the_node_takes_it_for_a_stall() -> None:
    restart_s = 30  # a new assembly process imports PaddleX: a few seconds
    assert TRIES * t.ASSEMBLY_S + restart_s < t.STALL_S
    assert t.PAGE_READ_S < t.STALL_S  # the loop itself waits for it


def test_a_pdf_page_can_wait_for_those_of_another_job_that_hang() -> None:
    restart_s = 5
    # read ahead before it, all of them hanging; nothing else is drawn by these processes
    ahead = math.ceil(READ_THREADS / PDF_PROCESSES)
    assert ahead * (t.DRAW_S + restart_s) < t.PAGE_READ_S


def test_a_worker_s_limits_end_before_the_node_gives_up_on_it() -> None:
    assert t.LOAD_S < t.WORKER_START_S  # it loads one model before it is ready
    assert max(t.BATCH_S, t.LOAD_S, t.WORKER_START_S) < t.BUSY_STALL_S


def test_a_load_or_a_start_that_always_hangs_uses_up_the_worker_s_restarts() -> None:
    # neither fails a job, so nothing else would end it; a load comes after a good start,
    # which takes under a minute, most of it stopping the process before
    assert t.MAX_RESTARTS * (t.LOAD_S + 60) < t.RESTART_WINDOW_S
    assert t.MAX_RESTARTS * (t.WORKER_START_S + 60) < t.RESTART_WINDOW_S

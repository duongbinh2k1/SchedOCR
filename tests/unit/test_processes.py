"""The child processes that assemble pages and draw page views."""

from __future__ import annotations

import os
import signal
import threading
import time
from collections.abc import Iterator
from functools import partial
from pathlib import Path

import pytest

from schedocr.processes import ProcessDiedError, Processes


@pytest.fixture
def make() -> Iterator[list[Processes]]:
    made: list[Processes] = []
    yield made
    for p in made:
        p.close(timeout_s=5)


def _pid() -> int:
    return os.getpid()


def _die() -> None:
    os._exit(3)


def _die_once(seen: Path) -> int:
    if not seen.exists():
        seen.touch()
        os._exit(3)
    return os.getpid()


def _slowly(first: Path) -> None:
    """The first process to come here starts 2 s late."""
    try:
        first.touch(exist_ok=False)
    except FileExistsError:
        return
    time.sleep(2)


def test_a_call_that_kills_its_process_fails_and_no_other_is_touched(
    make: list[Processes],
) -> None:
    p = Processes("test", 2, timeout_s=60)
    make.append(p)
    died = p.submit(_die)
    others = [p.submit(_pid) for _ in range(6)]  # behind it, or beside it
    with pytest.raises(ProcessDiedError, match=r"its test process died \(see"):
        died.result(30)
    assert os.getpid() not in {f.result(30) for f in others}


def test_a_call_is_tried_again_in_a_new_process(tmp_path: Path, make: list[Processes]) -> None:
    p = Processes("test", 1, timeout_s=60, tries=2)
    make.append(p)
    first = p.submit(_pid).result(30)
    assert p.submit(_die_once, tmp_path / "seen").result(30) != first
    with pytest.raises(ProcessDiedError, match="died 2 times"):
        p.submit(_die).result(30)
    assert p.submit(_pid).result(30)  # and the next call has a process again


def test_a_call_past_its_time_limit_ends_its_process(make: list[Processes]) -> None:
    p = Processes("test", 1, timeout_s=0.3)
    make.append(p)
    with pytest.raises(ProcessDiedError):
        p.submit(time.sleep, 3600).result(30)


def test_a_process_killed_while_idle_costs_no_call_that_may_be_tried_again(
    make: list[Processes],
) -> None:
    p = Processes("test", 1, timeout_s=60, tries=2)
    make.append(p)
    os.kill(p.submit(_pid).result(30), signal.SIGKILL)
    assert p.submit(_pid).result(30)


def test_warm_up_waits_for_every_process(tmp_path: Path, make: list[Processes]) -> None:
    p = Processes("test", 3, timeout_s=60, init=partial(_slowly, tmp_path / "first"))
    make.append(p)
    assert p.children() == []  # none before it is needed
    started = time.monotonic()
    p.warm_up(30)
    assert time.monotonic() - started > 2
    # what close() ends: the processes themselves, which an executor does not expose
    assert len([c for c in p.children() if c.is_alive()]) == 3


def test_a_process_that_cannot_start_is_reported(make: list[Processes]) -> None:
    p = Processes("test", 1, timeout_s=60, init=_die)
    make.append(p)
    with pytest.raises(RuntimeError, match="a test process did not start"):
        p.warm_up(30)
    slow = Processes("test", 1, timeout_s=60, init=partial(time.sleep, 3600))
    make.append(slow)
    with pytest.raises(RuntimeError, match="a test process did not start"):
        slow.warm_up(1)


def test_closing_ends_a_stuck_call_and_cancels_the_waiting_ones() -> None:
    p = Processes("test", 1, timeout_s=3600, tries=2)
    stuck, waiting = p.submit(time.sleep, 3600), p.submit(_pid)
    while not (children := p.children()) or not stuck.running():
        time.sleep(0.01)
    closing = threading.Thread(target=p.close, args=(1,), daemon=True)
    closing.start()
    closing.join(20)
    try:
        assert not closing.is_alive(), "closing hangs on the stuck process"
        with pytest.raises(ProcessDiedError):
            stuck.result(5)
        assert waiting.cancelled()
        assert not any(c.is_alive() for c in children) and p.children() == []  # none started anew
    finally:
        for child in children:  # so a failure here does not hang the test run
            child.kill()

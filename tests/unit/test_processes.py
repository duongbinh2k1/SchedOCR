"""The child processes that assemble pages and draw page views."""

from __future__ import annotations

import os
import signal
import threading
import time
import weakref
from collections.abc import Iterator
from concurrent.futures import Future
from concurrent.futures.process import BrokenProcessPool
from functools import partial
from pathlib import Path
from typing import Any

import pytest

from schedocr import timeouts
from schedocr.processes import ProcessDiedError, Processes, in_new_process
from schedocr.runtime import checks
from schedocr.threads import DaemonThreads


@pytest.fixture(autouse=True)
def soon(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(timeouts, "EXIT_S", 1)


@pytest.fixture
def make() -> Iterator[list[Processes]]:
    made: list[Processes] = []
    yield made
    for p in made:
        p.close()


def _pid() -> int:
    return os.getpid()


def _die() -> None:
    os._exit(3)


def _die_of(*args: object) -> None:
    os._exit(3)


def _die_once(seen: Path) -> int:
    if not seen.exists():
        seen.touch()
        os._exit(3)
    return os.getpid()


class _UnreadableError(Exception):
    """An exception that cannot be made again from what is sent of it."""

    def __init__(self, a: str, b: str) -> None:
        super().__init__(a)


def _fail_unreadably() -> None:
    raise _UnreadableError("a", "b")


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


def test_a_process_killed_while_idle_costs_the_next_call_nothing(
    tmp_path: Path, make: list[Processes]
) -> None:
    def kill_idle(p: Processes) -> None:
        make.append(p)
        os.kill(p.submit(_pid).result(30), signal.SIGKILL)
        while not p._processes[0]._broken:  # not noticed yet
            time.sleep(0.01)

    once = Processes("test", 1, timeout_s=60)
    kill_idle(once)
    assert once.submit(_pid).result(30)
    twice = Processes("test", 1, timeout_s=60, tries=2)
    kill_idle(twice)
    assert twice.submit(_die_once, tmp_path / "seen").result(30)  # it still has its second try


def test_an_answer_that_cannot_be_read_is_told_apart_from_a_crash(
    make: list[Processes], caplog: pytest.LogCaptureFixture
) -> None:
    p = Processes("test", 1, timeout_s=60)
    make.append(p)
    with pytest.raises(ProcessDiedError):
        p.submit(_fail_unreadably).result(30)
    assert "missing 1 required positional argument" in caplog.text


def test_closing_while_a_process_starts_leaves_none_running(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    p = Processes("test", 1, timeout_s=3600)
    starting = threading.Event()
    executor = p._processes[0]
    submit = executor.submit

    def slowly(*args: Any) -> Future[Any]:
        starting.set()
        time.sleep(0.3)  # close() comes now
        return submit(*args)

    monkeypatch.setattr(executor, "submit", slowly)
    call = p.submit(time.sleep, 3600)
    assert starting.wait(10)
    p.close()
    with pytest.raises(ProcessDiedError):
        call.result(10)  # ended with its process, not after an hour
    with pytest.raises(RuntimeError, match="closed"):
        p.submit(_pid)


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
    with pytest.raises(RuntimeError, match="the test process did not start"):
        p.warm_up(30)
    slow = Processes("test", 1, timeout_s=60, init=partial(time.sleep, 3600))
    make.append(slow)
    with pytest.raises(RuntimeError, match="the test process did not start"):
        slow.warm_up(1)


def test_a_result_is_not_kept_once_its_caller_has_let_go_of_it() -> None:
    class Image:
        pass

    threads = DaemonThreads("test", 1)
    made = threads.submit(Image)
    image = weakref.ref(made.result(10))
    del made
    give_up = time.monotonic() + 10
    while image() is not None and time.monotonic() < give_up:
        time.sleep(0.01)
    assert image() is None
    threads.close()


def test_closing_ends_a_stuck_call_and_cancels_the_waiting_ones(
    caplog: pytest.LogCaptureFixture,
) -> None:
    p = Processes("test", 1, timeout_s=3600, tries=2)
    stuck, waiting = p.submit(time.sleep, 3600), p.submit(_pid)
    while not (children := p.children()) or not stuck.running():
        time.sleep(0.01)
    closing = threading.Thread(target=p.close, daemon=True)
    closing.start()
    closing.join(20)
    try:
        assert not closing.is_alive(), "closing hangs on the stuck process"
        with pytest.raises(ProcessDiedError):
            stuck.result(5)
        assert waiting.cancelled() and "died" not in caplog.text  # it did not die: we ended it
        assert not any(c.is_alive() for c in children) and p.children() == []  # none started anew
    finally:
        for child in children:  # so a failure here does not hang the test run
            child.kill()


def test_a_call_in_a_process_of_its_own_comes_back_or_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert in_new_process(_pid) != os.getpid()
    with pytest.raises(ValueError, match="invalid literal"):
        in_new_process(int, "x")
    with pytest.raises(BrokenProcessPool):
        in_new_process(_die)
    monkeypatch.setattr(checks, "_fill", _die_of)
    with pytest.raises(BrokenProcessPool):  # a runtime that crashes: the check does not hang
        checks.check_budget(1, 1)

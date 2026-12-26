"""Worker processes behind ZeroMQ, with the fake runtime (no GPU)."""

from __future__ import annotations

import multiprocessing
import os
import signal
import tempfile
import threading
import time
from pathlib import Path

import pytest
import zmq

import fakes
from node_support import W0, W1, a_model, next_news, process_pool, run
from schedocr import timeouts
from schedocr.core.commands import Load, Loaded, WorkerDied
from schedocr.core.events import Ev
from schedocr.core.ids import WorkerId
from schedocr.core.kinds import ModelKey, TaskKind
from schedocr.eventlog import read_events
from schedocr.node.assembly import ProcessAssembly
from schedocr.node.pool import News, ProcessPool, StartFailed, WorkerStarted
from schedocr.worker.process import WorkerConfig
from schedocr.worker.protocol import Request


def _kill(pool: ProcessPool, worker: WorkerId) -> None:
    """At once, and seen to be over; the pool has not looked yet."""
    process = pool._processes[worker].process
    process.kill()
    process.join()


def _cannot_start(pool: ProcessPool, worker: WorkerId, tmp_path: Path) -> None:
    """From now on: the runtime its catalog names does not exist."""
    bad = fakes.fake_catalog(tmp_path / "bad.yaml", runtime="no-such-runtime")
    pool._configs[worker] = WorkerConfig(worker, bad, None, plugins=("fakes",))


def test_worker_and_assembly_processes_run_jobs_end_to_end(tmp_path: Path) -> None:
    catalog = fakes.fake_catalog(tmp_path / "models.yaml", workflow="ppstructure-fake")
    pool = process_pool(catalog, [W0, W1])
    assembly = ProcessAssembly("ppstructure-fake", processes=2, plugins=("fakes",))
    try:
        finished = run(
            pool, catalog, tmp_path / "events.jsonl", workers=[W0, W1], assembly=assembly
        )
    finally:
        pool.close()
    assert len(finished) == 6 and all(len(p.outputs) == 7 for p, _ in finished)


def test_a_page_that_ends_its_assembly_process_is_assembled_once_more(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SCHEDOCR_TEST_DIR", str(tmp_path))
    catalog = fakes.fake_catalog(tmp_path / "models.yaml", workflow="ppstructure-fake")
    pool = process_pool(catalog)
    assembly = ProcessAssembly(
        "ppstructure-dies", processes=2, plugins=("fakes", "failing_assembly")
    )
    log = tmp_path / "events.jsonl"
    try:
        finished = run(pool, catalog, log, assembly=assembly)
    finally:
        pool.close()
    # j0's pages lived through one death each; j1's kill their process every time
    assert sorted(str(o.page.job_id) for o, _ in finished) == ["j0", "j0", "j2", "j2"]
    [failed] = read_events(log, Ev.JOB_FAILED)
    assert failed["job"] == "j1" and "its assembly process died 2 times" in failed["reason"]


def test_a_page_that_hangs_its_assembly_fails_its_job_alone(tmp_path: Path) -> None:
    catalog = fakes.fake_catalog(tmp_path / "models.yaml", workflow="ppstructure-fake")
    pool = process_pool(catalog)
    assembly = ProcessAssembly(
        "ppstructure-hangs-on-j1", 2, plugins=("fakes", "failing_assembly"), timeout_s=0.5
    )
    log = tmp_path / "events.jsonl"
    try:
        finished = run(pool, catalog, log, assembly=assembly)
    finally:
        pool.close()
    assert sorted(str(o.page.job_id) for o, _ in finished) == ["j0", "j0", "j2", "j2"]
    [failed] = read_events(log, Ev.JOB_FAILED)
    assert failed["job"] == "j1" and "its assembly process died 2 times" in failed["reason"]


def test_the_other_workers_go_on_while_one_restarts(tmp_path: Path) -> None:
    catalog = fakes.fake_catalog(tmp_path / "models.yaml")
    pool = process_pool(catalog, [W0, W1])
    try:
        _kill(pool, W0)
        assert next_news(pool) == [WorkerDied(W0, "process exited with -9")]
        pool.restart(W0)  # returns at once: the new process starts in the background
        pool.send(W1, Request(Load(W1, a_model(catalog))))
        [reply] = next_news(pool)
        assert isinstance(reply, Loaded) and pool.starting  # w0 still warming up
        assert next_news(pool) == [WorkerStarted(W0)] and not pool.starting
        pool.send(W0, Request(Load(W0, a_model(catalog))))
        assert isinstance(next_news(pool)[0], Loaded)
    finally:
        pool.close()


def test_the_last_words_of_a_worker_that_ended_while_another_was_stopped_are_heard(
    tmp_path: Path,
) -> None:
    pool = process_pool(fakes.fake_catalog(tmp_path / "models.yaml"))
    try:
        pool.send(W0, Request(Load(W0, ModelKey(TaskKind.TABLE, "no-such"))))
        dying = pool._processes[W0]
        dying.process.join(20)
        pool._check(dying)  # receive() polled before it replied, and then was held up
        [died] = pool.receive(0)
        assert isinstance(died, WorkerDied) and "no-such" in died.reason
    finally:
        pool.close()


def test_a_worker_that_does_not_start_again_is_stopped_and_closing_does_not_hang(
    tmp_path: Path,
) -> None:
    pool = process_pool(fakes.fake_catalog(tmp_path / "models.yaml"), [W0, W1])
    try:
        _cannot_start(pool, W0, tmp_path)
        _kill(pool, W0)
        next_news(pool)
        pool.restart(W0)
        assert next_news(pool) == [StartFailed(W0, "exited with 1")]
        assert not pool.starting and not pool._processes[W0].process.is_alive()
        assert pool._processes[W1].process.is_alive()
    finally:
        pool.close()  # returns, with w1 stopped cleanly


def test_a_start_that_takes_too_long_is_given_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pool = process_pool(fakes.fake_catalog(tmp_path / "models.yaml"))
    try:
        _kill(pool, W0)
        next_news(pool)
        monkeypatch.setattr(timeouts, "WORKER_START_S", 0)
        pool.restart(W0)
        assert next_news(pool) == [StartFailed(W0, "timed out")]
        assert not pool._processes[W0].process.is_alive()
    finally:
        pool.close()


def test_a_worker_that_dies_while_it_starts_again_comes_back_once(tmp_path: Path) -> None:
    pool = process_pool(fakes.fake_catalog(tmp_path / "models.yaml"))
    try:
        _kill(pool, W0)
        next_news(pool)
        pool.restart(W0)
        _kill(pool, W0)
        assert next_news(pool) == [StartFailed(W0, "exited with -9")]
        pool.restart(W0)
        assert next_news(pool) == [WorkerStarted(W0)]
        assert pool.receive(100) == []
    finally:
        pool.close()


def test_only_an_idle_worker_is_sent_a_request_and_only_one_gone_is_restarted(
    tmp_path: Path,
) -> None:
    catalog = fakes.fake_catalog(tmp_path / "models.yaml")
    pool = process_pool(catalog)
    try:
        with pytest.raises(RuntimeError, match="w0 is idle, not gone"):
            pool.restart(W0)
        pool.send(W0, Request(Load(W0, a_model(catalog))))
        with pytest.raises(RuntimeError, match="w0 is busy, not idle"):
            pool.send(W0, Request(Load(W0, a_model(catalog))))
    finally:
        pool.close()


def test_a_request_to_a_process_already_gone_is_reported_as_not_sent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    catalog = fakes.fake_catalog(tmp_path / "models.yaml")
    pool = process_pool(catalog)
    try:
        _kill(pool, W0)

        def no_peer(*args: object, **kwargs: object) -> None:
            raise zmq.Again()

        monkeypatch.setattr(pool._processes[W0].sock, "send", no_peer)
        pool.send(W0, Request(Load(W0, a_model(catalog))))
        assert next_news(pool) == [WorkerDied(W0, "process gone (exit code -9)", sent=False)]
    finally:
        pool.close()


@pytest.mark.parametrize("wait_s", [0.0, 0.5])  # sent before or after ZeroMQ sees it go
def test_a_request_to_a_dead_worker_is_not_waited_for(tmp_path: Path, wait_s: float) -> None:
    catalog = fakes.fake_catalog(tmp_path / "models.yaml")
    pool = process_pool(catalog)
    try:
        _kill(pool, W0)  # by the OOM killer, say, while it had nothing to do
        time.sleep(wait_s)
        news: list[News] = []

        def loop() -> None:
            pool.send(W0, Request(Load(W0, a_model(catalog))))
            news.extend(next_news(pool))

        thread = threading.Thread(target=loop, daemon=True)
        thread.start()
        thread.join(10)
        assert not thread.is_alive(), "the node loop hangs on a dead worker"
        assert [type(n) for n in news] == [WorkerDied]
    finally:
        pool.close()


def test_an_idle_worker_that_dies_is_reported_once(tmp_path: Path) -> None:
    pool = process_pool(fakes.fake_catalog(tmp_path / "models.yaml"), [W0, W1])
    try:
        _kill(pool, W1)
        assert next_news(pool) == [WorkerDied(W1, "process exited with -9")]
        assert pool.receive(100) == []
    finally:
        pool.close()


def test_the_work_of_a_dead_worker_process_moves_to_the_other(tmp_path: Path) -> None:
    catalog = fakes.fake_catalog(tmp_path / "models.yaml", die_on="j1", die_once=tmp_path / "x")
    pool = process_pool(catalog, [W0, W1])
    try:
        finished = run(pool, catalog, tmp_path / "events.jsonl", workers=[W0, W1])
    finally:
        pool.close()
    assert len(finished) == 6
    [died] = read_events(tmp_path / "events.jsonl", Ev.WORKER_DIED)
    assert "exited with 3" in died["reason"]


def test_a_job_that_kills_workers_fails_alone_and_the_workers_come_back(tmp_path: Path) -> None:
    # every model exits its process when it meets job j1 (02-architecture §2.5): the dead
    # worker is restarted, j1's tasks run again alone, kill again, and only j1 fails
    catalog = fakes.fake_catalog(tmp_path / "models.yaml", die_on="j1")
    pool = process_pool(catalog, [W0, W1])
    log = tmp_path / "events.jsonl"
    try:
        finished = run(pool, catalog, log, workers=[W0, W1])
    finally:
        pool.close()
    assert {str(o.page.job_id) for o, _ in finished} == {"j0", "j2"}
    [failed] = read_events(log, Ev.JOB_FAILED)
    assert failed["job"] == "j1" and "crashed a worker twice" in failed["reason"]
    died = list(read_events(log, Ev.WORKER_DIED))
    restarted = list(read_events(log, Ev.WORKER_RESTARTED))
    # j1's two pages may each kill a worker on its lone retry: two or three deaths
    assert len(died) >= 2 and len(restarted) == len(died)


def test_a_job_that_hangs_a_worker_fails_alone(tmp_path: Path) -> None:
    # nothing in Python could interrupt it: the process ends itself, and is replaced
    catalog = fakes.fake_catalog(tmp_path / "models.yaml", hang_on="j1")
    pool = process_pool(catalog, [W0, W1], batch_timeout_s=0.5)
    log = tmp_path / "events.jsonl"
    try:
        finished = run(pool, catalog, log, workers=[W0, W1])
    finally:
        pool.close()
    assert {str(o.page.job_id) for o, _ in finished} == {"j0", "j2"}
    assert [e["job"] for e in read_events(log, Ev.JOB_FAILED)] == ["j1"]
    assert all("exited with 1" in e["reason"] for e in read_events(log, Ev.WORKER_DIED))


def test_a_load_may_take_longer_than_a_batch(tmp_path: Path) -> None:
    catalog = fakes.fake_catalog(tmp_path / "models.yaml", load_s=0.6)
    pool = process_pool(catalog, batch_timeout_s=0.3)
    log = tmp_path / "events.jsonl"
    try:
        finished = run(pool, catalog, log, jobs=1)
    finally:
        pool.close()
    assert len(finished) == 2 and not list(read_events(log, Ev.WORKER_DIED))


def test_a_run_with_no_worker_left_stops_with_an_error(tmp_path: Path) -> None:
    catalog = fakes.fake_catalog(tmp_path / "models.yaml", die_on="j1")
    pool = process_pool(catalog)
    _cannot_start(pool, W0, tmp_path)
    try:
        with pytest.raises(RuntimeError, match="no live worker"):
            run(pool, catalog, tmp_path / "events.jsonl")
    finally:
        pool.close()


def test_a_pool_whose_worker_cannot_start_says_so_at_once(tmp_path: Path) -> None:
    catalog = fakes.fake_catalog(tmp_path / "models.yaml", runtime="no-such-runtime")
    with pytest.raises(RuntimeError, match="w0 did not start: exited"):
        process_pool(catalog)


def test_ctrl_c_is_left_to_the_node(tmp_path: Path) -> None:
    pool = process_pool(fakes.fake_catalog(tmp_path / "models.yaml"))
    assembly = ProcessAssembly("ppstructure-fake", processes=1, plugins=("fakes",))
    try:
        assembly.warm_up()
        children = [pool._processes[W0].process, *assembly._processes.children()]
        assert len(children) == 2
        for child in children:  # what a terminal's Ctrl-C does to the process group
            os.kill(child.pid or 0, signal.SIGINT)
        time.sleep(1)
        assert all(child.is_alive() for child in children)
    finally:
        assembly.close()
        pool.close()


def test_closing_does_not_wait_for_a_busy_worker(tmp_path: Path) -> None:
    catalog = fakes.fake_catalog(tmp_path / "models.yaml")
    pool = process_pool(catalog)
    process = pool._processes[W0].process
    pool.send(W0, Request(Load(W0, a_model(catalog))))  # its reply never read
    started = time.monotonic()
    pool.close()
    assert time.monotonic() - started < 10  # not what a worker told to stop gets
    assert not process.is_alive()


def test_closing_terminates_a_worker_that_does_not_stop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(timeouts, "WORKER_STOP_S", 0.5)
    pool = process_pool(fakes.fake_catalog(tmp_path / "models.yaml"))
    process = pool._processes[W0].process
    os.kill(process.pid or 0, signal.SIGSTOP)
    pool.close()
    assert not process.is_alive()


def test_a_pool_interrupted_while_starting_leaves_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    before = set(multiprocessing.active_children())
    seen: list[int] = []

    def interrupted(self: ProcessPool, timeout_ms: int) -> list[News]:
        seen.append(len(self._processes))
        raise KeyboardInterrupt

    monkeypatch.setattr(ProcessPool, "receive", interrupted)
    with pytest.raises(KeyboardInterrupt):
        process_pool(fakes.fake_catalog(tmp_path / "models.yaml"), [W0, W1])
    assert seen == [2] and set(multiprocessing.active_children()) <= before
    assert not list(tmp_path.glob("schedocr-*"))


@pytest.mark.parametrize("step", ["bind", "start"])
def test_a_worker_that_cannot_be_set_up_raises_instead_of_hanging(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, step: str
) -> None:
    catalog = fakes.fake_catalog(tmp_path / "models.yaml")
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    before = set(multiprocessing.active_children())

    def fail(*args: object) -> None:
        raise OSError(f"{step} failed")

    match step:
        case "bind":
            monkeypatch.setattr(zmq.Socket, "bind", fail)
        case "start":
            monkeypatch.setattr(multiprocessing.get_context("spawn").Process, "start", fail)
    raised: list[str] = []

    def build() -> None:
        try:
            process_pool(catalog)
        except OSError as e:
            raised.append(str(e))

    thread = threading.Thread(target=build, daemon=True)  # a hang must fail, not block, the test
    thread.start()
    thread.join(20)
    assert not thread.is_alive() and raised == [f"{step} failed"]
    assert set(multiprocessing.active_children()) <= before
    assert not list(tmp_path.glob("schedocr-*"))

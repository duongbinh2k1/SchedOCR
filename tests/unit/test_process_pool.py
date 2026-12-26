"""Worker processes behind ZeroMQ, with the fake runtime (no GPU)."""

from __future__ import annotations

import multiprocessing
import tempfile
import threading
from multiprocessing.process import BaseProcess
from pathlib import Path

import pytest
import zmq
from test_node import run

import fakes
from schedocr.core.commands import Result
from schedocr.core.events import Ev
from schedocr.core.ids import WorkerId
from schedocr.eventlog import read_events
from schedocr.lifecycle import processes_of
from schedocr.node.assembly import ProcessAssembly
from schedocr.node.pool import ProcessPool
from schedocr.worker.process import WorkerConfig


def pool(catalog: Path, names: list[str]) -> ProcessPool:
    return ProcessPool(
        [
            WorkerConfig(WorkerId(n), catalog, None, runtime="fake", plugins=("fakes",))
            for n in names
        ]
    )


def test_worker_and_assembly_processes_run_jobs_end_to_end(tmp_path: Path) -> None:
    catalog = fakes.fake_catalog(tmp_path / "models.yaml", workflow="ppstructure-fake")
    p = pool(catalog, ["w0", "w1"])
    assembly = ProcessAssembly("ppstructure-fake", processes=2, plugins=("fakes",))
    try:
        finished = run(p, catalog, tmp_path / "events.jsonl", assembly=assembly)
    finally:
        p.close()
    assert len(finished) == 6 and all(len(p.outputs) == 7 for p, _ in finished)


def test_warm_up_waits_for_a_slow_assembly_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SCHEDOCR_TEST_SLOW_FLAG", str(tmp_path / "slow"))
    assembly = ProcessAssembly("ppstructure-fake", processes=2, plugins=("fakes", "slow_first"))
    try:
        assembly.warm_up()  # one process starts 3 s after the other
        # the processes the cleanup stops are found
        assert len([p for p in processes_of(assembly._pool) if p.is_alive()]) == 2
    finally:
        assembly.close()


def test_a_worker_that_cannot_be_restarted_is_stopped_and_closing_does_not_hang(
    tmp_path: Path,
) -> None:
    catalog = fakes.fake_catalog(tmp_path / "models.yaml")
    p = pool(catalog, ["w0", "w1"])
    try:
        # w0 dies; its replacement cannot start
        p._configs[WorkerId("w0")] = WorkerConfig(
            WorkerId("w0"), catalog, None, runtime="no-such-runtime"
        )
        p._procs[WorkerId("w0")].kill()
        p.restart(WorkerId("w0"))
        while p.starting:
            p.receive(100)
        [(worker, failure)] = p.started()
        assert worker == "w0" and failure is not None and "exited" in failure
        assert not p._procs[WorkerId("w0")].is_alive()
        assert p.workers == [WorkerId("w1")]
    finally:
        p.close()  # returns, with w1 stopped cleanly


def test_the_other_workers_go_on_while_one_restarts(tmp_path: Path) -> None:
    import time

    from schedocr.config.loader import load_catalog
    from schedocr.core.commands import Load as LoadCommand
    from schedocr.core.commands import Loaded
    from schedocr.worker.protocol import Request

    catalog = fakes.fake_catalog(tmp_path / "models.yaml")
    model = next(iter(load_catalog(catalog).use.values()))
    w0, w1 = WorkerId("w0"), WorkerId("w1")
    p = pool(catalog, ["w0", "w1"])
    try:
        p._procs[w0].kill()
        p._procs[w0].join()
        p.restart(w0)  # returns at once: the new process starts in the background
        assert p.starting
        p.send(w1, Request(LoadCommand(w1, model)))
        replies: list[object] = []
        while not replies:
            replies.extend(p.receive(100))
        assert [type(r) for r in replies] == [Loaded] and p.starting  # w0 still warming up
        deadline = time.monotonic() + 60
        while p.starting and time.monotonic() < deadline:
            p.receive(100)
        assert p.started() == [(w0, None)]
    finally:
        p.close()


def test_a_request_to_a_process_already_gone_is_reported_as_not_sent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import zmq

    from schedocr.config.loader import load_catalog
    from schedocr.core.commands import Load as LoadCommand
    from schedocr.core.commands import WorkerDied
    from schedocr.worker.protocol import Request

    catalog = fakes.fake_catalog(tmp_path / "models.yaml")
    model = next(iter(load_catalog(catalog).use.values()))
    w0 = WorkerId("w0")
    p = pool(catalog, ["w0"])
    try:
        p._procs[w0].kill()
        p._procs[w0].join()

        def no_peer(*args: object, **kwargs: object) -> None:
            raise zmq.Again()

        monkeypatch.setattr(p._socks[w0], "send", no_peer)
        p.send(w0, Request(LoadCommand(w0, model)))
        replies = p.receive(100)
        assert [(type(r), r.sent) for r in replies if isinstance(r, WorkerDied)] == [
            (WorkerDied, False)
        ]
    finally:
        p.close()


def test_closing_does_not_wait_on_a_worker_known_dead(tmp_path: Path) -> None:
    import os
    import signal
    import time

    catalog = fakes.fake_catalog(tmp_path / "models.yaml")
    w0 = WorkerId("w0")
    p = pool(catalog, ["w0"])
    proc = p._procs[w0]
    try:
        # it replied WorkerDied and is still on its way out: it will answer nothing more
        assert proc.pid is not None
        os.kill(proc.pid, signal.SIGSTOP)
        p._forget(w0)
        started = time.monotonic()
        p.close()
        assert time.monotonic() - started < 20  # not STOP_TIMEOUT_MS (30 s) for a Stop reply
        assert not proc.is_alive()
    finally:
        if proc.is_alive():
            proc.kill()
            proc.join()


def test_assembly_processes_all_start_when_warmed_up() -> None:
    assembly = ProcessAssembly("ppstructure-fake", processes=3, plugins=("fakes",))
    try:
        assembly.warm_up()
        assert len(multiprocessing.active_children()) >= 3
    finally:
        assembly.close()


def test_the_work_of_a_dead_worker_process_moves_to_the_other(tmp_path: Path) -> None:
    catalog = fakes.fake_catalog(tmp_path / "models.yaml", die_on="j1", die_once=tmp_path / "x")
    p = pool(catalog, ["w0", "w1"])
    try:
        finished = run(p, catalog, tmp_path / "events.jsonl")
    finally:
        p.close()
    assert len(finished) == 6
    [died] = read_events(tmp_path / "events.jsonl", Ev.WORKER_DIED)
    assert "exited with 3" in died["reason"]


def test_a_job_that_kills_workers_fails_alone_and_the_workers_come_back(tmp_path: Path) -> None:
    # every model exits its process when it meets job j1 (02-architecture §2.5): the dead
    # worker is restarted, j1's tasks run again alone, kill again, and only j1 fails
    catalog = fakes.fake_catalog(tmp_path / "models.yaml", die_on="j1")
    p = pool(catalog, ["w0", "w1"])
    try:
        finished = run(p, catalog, tmp_path / "events.jsonl")
    finally:
        p.close()
    log = tmp_path / "events.jsonl"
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
    p = ProcessPool(
        [
            WorkerConfig(WorkerId(n), catalog, None, runtime="fake", plugins=("fakes",),
                         command_timeout_s=0.5)
            for n in ("w0", "w1")
        ]
    )  # fmt: skip
    log = tmp_path / "events.jsonl"
    try:
        finished = run(p, catalog, log)
    finally:
        p.close()
    assert {str(o.page.job_id) for o, _ in finished} == {"j0", "j2"}
    assert [e["job"] for e in read_events(log, Ev.JOB_FAILED)] == ["j1"]
    assert all("exited with 1" in e["reason"] for e in read_events(log, Ev.WORKER_DIED))


def test_a_load_may_take_longer_than_a_batch(tmp_path: Path) -> None:
    catalog = fakes.fake_catalog(tmp_path / "models.yaml", load_s=0.6)
    p = ProcessPool([WorkerConfig(WorkerId("w0"), catalog, None, runtime="fake",
                                  plugins=("fakes",), command_timeout_s=0.3)])  # fmt: skip
    log = tmp_path / "events.jsonl"
    try:
        finished = run(p, catalog, log, jobs=1)
    finally:
        p.close()
    assert len(finished) == 2 and not list(read_events(log, Ev.WORKER_DIED))


def test_a_page_that_hangs_its_assembly_fails_its_job_alone(tmp_path: Path) -> None:
    catalog = fakes.fake_catalog(tmp_path / "models.yaml", workflow="ppstructure-fake")
    p = pool(catalog, ["w0"])
    assembly = ProcessAssembly(
        "ppstructure-hang-j1", processes=2, plugins=("fakes", "hanging_assembly"), timeout_s=0.5
    )
    log = tmp_path / "events.jsonl"
    try:
        finished = run(p, catalog, log, assembly=assembly)
    finally:
        p.close()
    assert sorted(str(o.page.job_id) for o, _ in finished) == ["j0", "j0", "j2", "j2"]
    [failed] = read_events(log, Ev.JOB_FAILED)
    assert failed["job"] == "j1" and "its process died twice" in failed["reason"]


def test_a_run_with_no_worker_left_stops_with_an_error(tmp_path: Path) -> None:
    import pytest

    catalog = fakes.fake_catalog(tmp_path / "models.yaml", die_on="j1")
    p = pool(catalog, ["w0"])
    # its replacement cannot start
    p._configs[WorkerId("w0")] = WorkerConfig(WorkerId("w0"), catalog, None, runtime="no-such")
    try:
        with pytest.raises(RuntimeError, match="no live worker"):
            run(p, catalog, tmp_path / "events.jsonl")
    finally:
        p.close()


def test_a_worker_that_cannot_start_is_reported_at_once(tmp_path: Path) -> None:
    import pytest

    catalog = fakes.fake_catalog(tmp_path / "models.yaml")
    bad = WorkerConfig(WorkerId("w0"), catalog, None, runtime="no-such-runtime")
    with pytest.raises(RuntimeError, match="did not start: exited"):
        ProcessPool([bad])


def test_assembly_processes_are_started_again_after_one_dies(tmp_path: Path) -> None:
    import os
    import signal

    from schedocr.node import assembly as assembly_module

    assembly = ProcessAssembly("ppstructure-fake", processes=1, plugins=("fakes",))
    try:
        assembly.warm_up()
        [pid] = {assembly._pool.submit(assembly_module._ping).result()}
        os.kill(pid, signal.SIGKILL)
        # the pool is broken once it notices; a submit then gets a fresh process
        for _ in range(100):
            if assembly._pool._broken:
                break
            multiprocessing.connection.wait([], timeout=0.05)
        catalog = fakes.fake_catalog(tmp_path / "models.yaml", workflow="ppstructure-fake")
        workers = pool(catalog, ["w0"])
        try:
            finished = run(workers, catalog, tmp_path / "events.jsonl", jobs=1, assembly=assembly)
        finally:
            workers.close()
        assert len(finished) == 2
    finally:
        assembly.close()


@pytest.mark.parametrize("wait_s", [0.0, 0.5])  # dead before or after ZeroMQ sees it go
def test_a_worker_that_dies_while_idle_is_reported_not_waited_for(
    tmp_path: Path, wait_s: float
) -> None:
    import threading
    import time

    from schedocr.config.loader import load_catalog
    from schedocr.core.commands import Load, WorkerDied
    from schedocr.worker.protocol import Request

    catalog = fakes.fake_catalog(tmp_path / "models.yaml")
    model = next(iter(load_catalog(catalog).use.values()))
    w0 = WorkerId("w0")
    p = pool(catalog, ["w0"])
    try:
        p._procs[w0].kill()  # the OOM killer, say, while it has nothing to do
        p._procs[w0].join()
        time.sleep(wait_s)
        replies: list[object] = []

        def loop() -> None:
            for _ in range(20):
                if any(isinstance(r, WorkerDied) for r in replies):
                    return
                if not replies and w0 not in p._busy and w0 in p._by_sock.values():
                    p.send(w0, Request(Load(w0, model)))
                replies.extend(p.receive(100))

        thread = threading.Thread(target=loop, daemon=True)
        thread.start()
        thread.join(10)
        assert not thread.is_alive(), "the node loop hangs on a dead worker"
        assert [type(r) for r in replies] == [WorkerDied]
    finally:
        p.close()


def test_an_idle_worker_that_dies_is_reported_without_being_sent_anything(
    tmp_path: Path,
) -> None:
    from schedocr.core.commands import WorkerDied

    catalog = fakes.fake_catalog(tmp_path / "models.yaml")
    p = pool(catalog, ["w0", "w1"])
    try:
        p._procs[WorkerId("w1")].kill()
        p._procs[WorkerId("w1")].join()
        assert p.receive(100) == [WorkerDied(WorkerId("w1"), "process exited with -9")]
        assert p.receive(100) == []  # once
    finally:
        p.close()


def test_ctrl_c_is_left_to_the_node(tmp_path: Path) -> None:
    import os
    import signal
    import time

    catalog = fakes.fake_catalog(tmp_path / "models.yaml")
    p = pool(catalog, ["w0"])
    assembly = ProcessAssembly("ppstructure-fake", processes=1, plugins=("fakes",))
    try:
        assembly.warm_up()
        worker = p._procs[WorkerId("w0")].pid
        assert worker is not None
        for pid in [
            worker,
            *(proc.pid for proc in processes_of(assembly._pool) if proc.pid is not None),
        ]:  # what a terminal's Ctrl-C does to the process group
            os.kill(pid, signal.SIGINT)
        time.sleep(1)
        assert p._procs[WorkerId("w0")].is_alive()
        assert all(proc.is_alive() for proc in processes_of(assembly._pool))
    finally:
        assembly.close()
        p.close()


def test_closing_does_not_wait_for_a_hung_assembly() -> None:
    import threading
    import time

    assembly = ProcessAssembly(
        "ppstructure-hang", processes=1, plugins=("fakes", "hanging_assembly")
    )
    assembly.warm_up()
    stuck = list(assembly._pool._processes.values())
    try:
        assembly.submit(None, None, False)  # type: ignore[arg-type]
        time.sleep(0.5)
        closing = threading.Thread(target=assembly.close, daemon=True)
        closing.start()
        closing.join(20)
        assert not closing.is_alive(), "closing hangs on the stuck process"
    finally:
        for proc in stuck:  # so a failure here does not hang the test run
            proc.kill()


def test_closing_does_not_wait_for_a_busy_worker(tmp_path: Path) -> None:
    import time

    from schedocr.config.loader import load_catalog
    from schedocr.core.commands import Load
    from schedocr.worker.protocol import Request

    catalog = fakes.fake_catalog(tmp_path / "models.yaml")
    model = next(iter(load_catalog(catalog).use.values()))
    p = pool(catalog, ["w0"])
    p.send(WorkerId("w0"), Request(Load(WorkerId("w0"), model)))  # its reply never read
    started = time.monotonic()
    p.close()
    assert time.monotonic() - started < 10  # not the 30 s a worker told to stop gets


def test_a_worker_restarted_again_while_starting_comes_back_once(tmp_path: Path) -> None:
    import time

    catalog = fakes.fake_catalog(tmp_path / "models.yaml")
    w0 = WorkerId("w0")
    p = pool(catalog, ["w0"])
    try:
        p._procs[w0].kill()
        p._procs[w0].join()
        p.restart(w0)
        p.restart(w0)  # died again before it was ready
        deadline = time.monotonic() + 60
        started: list[tuple[WorkerId, str | None]] = []
        while (p.starting or not started) and time.monotonic() < deadline:
            p.receive(100)
            started += p.started()
        assert started == [(w0, None)] and p.workers == [w0]
    finally:
        p.close()


def test_a_worker_whose_process_is_gone_is_no_longer_listed(tmp_path: Path) -> None:
    catalog = fakes.fake_catalog(tmp_path / "models.yaml")
    p = pool(catalog, ["w0", "w1"])
    try:
        p._procs[WorkerId("w0")].kill()
        p._procs[WorkerId("w0")].join()
        assert p.workers == [WorkerId("w1")]  # left down, as after its last restart
    finally:
        p.close()


def test_a_pool_interrupted_while_starting_leaves_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    catalog = fakes.fake_catalog(tmp_path / "models.yaml")
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    started: list[BaseProcess] = []

    def interrupted(self: ProcessPool, timeout_ms: int) -> list[Result]:
        started.extend(self._procs.values())
        raise KeyboardInterrupt

    monkeypatch.setattr(ProcessPool, "receive", interrupted)
    with pytest.raises(KeyboardInterrupt):
        pool(catalog, ["w0"])
    assert started and not any(p.is_alive() for p in started)
    assert not list(tmp_path.glob("schedocr-*"))


@pytest.mark.parametrize("step", ["bind", "start", "register"])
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
        case "register":  # its process runs by then
            monkeypatch.setattr(zmq.Poller, "register", fail)
    raised: list[str] = []

    def build() -> None:
        try:
            pool(catalog, ["w0"])
        except OSError as e:
            raised.append(str(e))

    thread = threading.Thread(target=build, daemon=True)  # a hang must fail, not block, the test
    thread.start()
    thread.join(20)
    assert not thread.is_alive() and raised == [f"{step} failed"]
    assert set(multiprocessing.active_children()) <= before
    assert not list(tmp_path.glob("schedocr-*"))

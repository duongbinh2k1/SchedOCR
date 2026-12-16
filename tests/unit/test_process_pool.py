"""Worker processes behind ZeroMQ, with the fake runtime (no GPU)."""

from __future__ import annotations

from pathlib import Path

from test_node import run

import fakes
from schedocr.core.events import Ev
from schedocr.core.ids import WorkerId
from schedocr.eventlog import read_events
from schedocr.node.assembly import ProcessAssembly
from schedocr.node.pool import ProcessPool
from schedocr.worker.process import WorkerConfig


def pool(catalog: Path, names: list[str]) -> ProcessPool:
    return ProcessPool(
        [
            WorkerConfig(WorkerId(n), "", catalog, None, runtime="fake", plugins=("fakes",))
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


def test_a_run_whose_workers_all_die_stops_with_an_error(tmp_path: Path) -> None:
    # every model exits the process when it meets job j1: both workers die on it in turn,
    # so j1's work can never finish; the run must end with an error, not hang
    catalog = fakes.fake_catalog(tmp_path / "models.yaml", die_on="j1")
    p = pool(catalog, ["w0", "w1"])
    try:
        try:
            run(p, catalog, tmp_path / "events.jsonl")
        except RuntimeError as e:
            assert "no live worker" in str(e)
        else:
            raise AssertionError("the run should have stopped")
    finally:
        p.close()
    died = read_events(tmp_path / "events.jsonl", Ev.WORKER_DIED)
    assert {e["worker"] for e in died} == {"w0", "w1"}
    assert all("exited" in e["reason"] for e in died)


def test_a_worker_that_cannot_start_is_reported_at_once(tmp_path: Path) -> None:
    import pytest

    catalog = fakes.fake_catalog(tmp_path / "models.yaml")
    bad = WorkerConfig(WorkerId("w0"), "", catalog, None, runtime="no-such-runtime")
    with pytest.raises(RuntimeError, match="did not start: exited"):
        ProcessPool([bad])

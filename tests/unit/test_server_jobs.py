"""What the server keeps of its jobs: their ids, states, documents and files."""

from __future__ import annotations

import weakref
from pathlib import Path

import pytest

from helpers import job
from schedocr.core.events import Ev, Event
from schedocr.pages import MAX_NAME_BYTES
from schedocr.server import intake
from schedocr.server.jobs import JobStore
from schedocr.workflow.base import PageDocument, PageOutputs, figure_link
from schedocr_bench.cli import DATASET
from schedocr_bench.dataset import ANNOTATIONS, load_pages
from server_support import FIGURE, Server, ended, png, with_figure


def test_an_id_names_one_job_for_as_long_as_the_server_runs(tmp_path: Path) -> None:
    s = Server(tmp_path, keep_ended=1)
    assert s.post("a.png", job="j0").status_code == 202
    assert s.post("a.png", job="j0").status_code == 409  # it runs
    s.done("j0", PageDocument("a", ()))
    s.http.delete("/jobs/j0")
    assert s.post("a.png", job="j0").status_code == 409  # forgotten by its client
    for name in ("j1", "j2"):
        s.post("a.png", job=name)
        s.done(name, PageDocument("a", ()))
    assert s.http.get("/jobs/j1").status_code == 404
    assert s.post("a.png", job="j1").status_code == 409  # dropped by the store


def test_the_id_of_a_job_that_was_refused_is_still_free(tmp_path: Path) -> None:
    s = Server(tmp_path)
    assert s.post("a.txt", job="j1").status_code == 415
    assert s.post("a.png", job="j1").status_code == 202


def test_a_job_without_an_id_gets_one_that_was_never_used(tmp_path: Path) -> None:
    s = Server(tmp_path)
    s.post("a.png", job="job-2")
    given = [s.post("a.png").json()["job"] for _ in range(2)]
    assert given == ["job-1", "job-3"]


def test_two_requests_with_one_id_at_once_make_one_job(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    s = Server(tmp_path)
    monkeypatch.setattr(s.intake, "check_id", lambda wanted: None)  # both were let through
    assert [s.post("a.png", job="j1").status_code for _ in range(2)] == [202, 409]
    assert len(s.queue.poll(0)) == 1 and s.http.get("/jobs/j1").json()["state"] == "queued"
    assert s.http.get("/jobs/j1/pages/0/image").status_code == 200  # the first is untouched


def test_sizes_are_capped_before_the_node_sees_a_job(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    s = Server(tmp_path)
    assert s.post("n" * 300 + ".png", job="long").status_code == 400
    monkeypatch.setattr(intake, "MAX_PAGE_PIXELS", 100)
    assert s.post("a.png", job="big").status_code == 413
    monkeypatch.setattr(intake, "MAX_PAGE_PIXELS", 10**9)
    monkeypatch.setattr(intake, "MAX_PAGES", 1)
    assert s.post("a.png", "b.png", job="many").status_code == 413
    monkeypatch.setattr(intake, "MAX_PAGES", 1000)
    # each page (30 x 20) is small enough; two of them together are not
    monkeypatch.setattr(intake, "MAX_JOB_PIXELS", 900)
    assert s.post("a.png", job="light").status_code == 202
    s.queue.poll(0)
    s.event(Ev.JOB_FAILED, job="light", latency_ns=1, reason="x")
    s.store.forget("light")
    r = s.post("a.png", "b.png", job="heavy")
    assert r.status_code == 413 and "page 2 is past it" in r.json()["error"]
    # a body of unknown size is refused before it is read
    r = s.http.post("/jobs", content=iter([b"x"]), headers={"content-type": "multipart/form-data"})
    assert r.status_code == 411
    assert not list((tmp_path / "spool").iterdir()) and s.queue.poll(0) == []


def test_every_dataset_page_is_within_the_intake_limits() -> None:
    if not (DATASET / ANNOTATIONS).exists():
        pytest.skip("no dataset here")
    pages = load_pages(DATASET)
    assert max(len(p.image.encode()) for p in pages) <= MAX_NAME_BYTES
    assert max(p.width * p.height for p in pages) <= intake.MAX_PAGE_PIXELS


def test_the_queue_finishes_once_closed_and_drained(tmp_path: Path) -> None:
    s = Server(tmp_path)
    s.post("a.png")
    s.queue.close()
    assert not s.queue.finished
    assert [j.job_id for j in s.queue.poll(0)] == ["job-1"]
    assert s.queue.finished


def test_the_store_keeps_a_bounded_number_of_ended_jobs() -> None:
    dropped: list[str] = []
    store = JobStore(keep_ended=2, on_drop=dropped.append)
    for n in range(4):
        ended(store, f"j{n}")
    assert [store.get(f"j{n}") is not None for n in range(4)] == [False, False, True, True]
    assert dropped == ["j0", "j1"]


def test_a_failed_job_is_heard_of_once_its_status_is_asked_for() -> None:
    store = JobStore()
    ended(store, "done")
    ended(store, "failed", failed=True)
    assert store.unclaimed() == 2
    store.get("done")
    store.get("failed")
    assert store.unclaimed() == 1  # the documents of the done one are still to be fetched
    store.result("done")
    assert store.unclaimed() == 0


class _Text(str):
    """A str that can be weakly referenced."""


@pytest.mark.parametrize("failed", [False, True])
def test_documents_are_freed_once_nobody_can_ask_for_them(failed: bool) -> None:
    store = JobStore()
    x = job("x")
    store.add(x)
    text = _Text("text")
    held = weakref.ref(text)
    store.on_page(PageOutputs(x.pages[0], {}, {}), PageDocument(text, ()))
    del text
    assert held() is not None
    fields = {"job": "x", "latency_ns": 1, "on_time": True, "reason": "boom"}
    store.on_event(Event(Ev.JOB_FAILED if failed else Ev.JOB_DONE, 0, fields))
    if not failed:
        assert held() is not None and store.forget("x")
    assert held() is None


def test_figures_are_not_kept_in_memory() -> None:
    store = JobStore()
    x = job("x")
    store.add(x)
    store.on_page(PageOutputs(x.pages[0], {}, {}), with_figure("a", b"jpeg"))
    store.on_event(Event(Ev.JOB_DONE, 0, {"job": "x", "latency_ns": 1, "on_time": True}))
    found = store.result("x")
    assert found is not None and found[1][0].images == {}  # the spool has them


def test_a_job_ending_clears_only_its_own_pages(tmp_path: Path) -> None:
    s = Server(tmp_path)
    s.post("a.png", job="x")
    s.post("a.png", job="x-p1")  # its page ids start with "x-p" too
    s.event(Ev.JOB_FAILED, job="x", latency_ns=1, reason="boom")
    assert s.spool.page("x", 0) is None and s.spool.page("x-p1", 0) is not None
    assert len(list((tmp_path / "spool").iterdir())) == 1


def test_the_files_of_the_oldest_done_jobs_go_when_they_take_too_much(tmp_path: Path) -> None:
    size = len(png())
    s = Server(tmp_path, keep_bytes=2 * size + 50)
    s.post("a.png", job="running")
    for n in range(3):
        s.post("a.png", job=f"j{n}")
        s.done(f"j{n}", with_figure("a", b"x" * 20))
    # 3 x (upload + 20 bytes of figure) is over the limit: j0's files went, its text did not
    for name, status in (("running", 200), ("j0", 404), ("j1", 200)):
        assert s.http.get(f"/jobs/{name}/pages/0/image").status_code == status, name
    assert s.http.get("/jobs/j0/result").status_code == 200
    assert len(list((tmp_path / "spool").iterdir())) == 3

    none_kept = Server(tmp_path / "2", keep_bytes=0)
    none_kept.post("a.png", job="j")
    none_kept.done("j", with_figure("a", b"x"))
    assert not list((tmp_path / "2" / "spool").iterdir())


def test_a_job_the_store_drops_takes_its_files_with_it(tmp_path: Path) -> None:
    s = Server(tmp_path, keep_ended=1)
    for name in ("j0", "j1"):
        s.post("a.png", job=name)
        s.done(name, PageDocument("a", ()))
    assert s.http.get("/jobs/j0").status_code == 404
    assert len(list((tmp_path / "spool").iterdir())) == 1


def test_figures_that_cannot_be_kept_do_not_stop_the_node(tmp_path: Path) -> None:
    s = Server(tmp_path)
    s.post("a.png", job="j1")
    [folder] = (tmp_path / "spool").iterdir()
    (folder / "figures").write_text("a file where the folder should go")
    s.done("j1", with_figure("a", b"x"))
    assert s.http.get("/jobs/j1/result").status_code == 200
    assert s.http.get(f"/jobs/j1/pages/0/{figure_link(FIGURE)}").status_code == 404

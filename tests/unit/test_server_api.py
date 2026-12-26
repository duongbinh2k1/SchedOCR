"""The HTTP API: what is asked of it, and what it answers."""

from __future__ import annotations

import asyncio
import io
import time
import zipfile
from pathlib import Path

import pytest
from PIL import Image as PILImage
from starlette.testclient import TestClient
from starlette.types import Message

from schedocr.core.events import Ev
from schedocr.core.units import NS_PER_S
from schedocr.pages import PageInfo
from schedocr.processes import ProcessDiedError
from schedocr.server.app import Answered
from schedocr.server.intake import Intake, RejectedError, Upload
from schedocr.workflow.base import PageDocument, PageOutputs, figure_link
from server_support import FIGURE, Server, png, with_figure


def test_a_job_is_stamped_on_receipt_and_queued(tmp_path: Path) -> None:
    s = Server(tmp_path)
    r = s.post("a.png", "b.png", job="j1")
    assert r.status_code == 202
    # deadline = arrival + 10 s + 5 s per page
    assert r.json() == {"job": "j1", "pages": 2, "deadline_in_s": 10 + 2 * 5}
    [job] = s.queue.poll(0)
    assert job.arrival_ns == 7 * NS_PER_S and [p.width for p in job.pages] == [30, 30]
    assert s.spool.source(job.pages[1]).path.name == "b.png"
    assert s.http.get("/jobs/j1").json()["state"] == "queued"


def test_bad_requests_are_refused(tmp_path: Path) -> None:
    s = Server(tmp_path)
    assert s.post("a.png", job="j1").status_code == 202
    assert s.post("a.png", job="j1").status_code == 409
    (tmp_path / "keep.txt").write_text("x")
    for bad in ("../x", "..", ".", ".hidden", "-x", "a/b", "x" * 65):
        assert s.post("a.png", job=bad).status_code == 400, bad
    assert s.post("a.txt").status_code == 415
    assert s.http.post("/jobs").status_code == 400
    assert s.http.get("/jobs/nope").status_code == 404
    r = s.http.post("/jobs", files=[("file", ("bad.png", b"not a PNG", "image/png"))])
    assert r.status_code == 400 and "bad.png: unreadable" in r.json()["error"]
    assert str(tmp_path) not in r.json()["error"]  # where the server keeps files is its own affair
    assert len(s.queue.poll(0)) == 1
    # a refused job leaves nothing in the spool, and nothing outside it is touched
    assert len(list((tmp_path / "spool").iterdir())) == 1
    assert (tmp_path / "keep.txt").exists()


@pytest.mark.parametrize(
    "name", ["bad.png", "bad\u00a0one.png", "bad\\one.png", "bad\u00a0one.pdf"]
)
def test_an_unreadable_file_is_named_once_and_its_place_not_told(tmp_path: Path, name: str) -> None:
    s = Server(tmp_path)
    upload = Upload(name, io.BytesIO(b"no such document"))
    with pytest.raises(RejectedError) as e:
        s.intake.accept([upload], None, 0)
    assert str(e.value).startswith(f"{name}: unreadable (")
    assert "/" not in str(e.value) and "spool" not in str(e.value)

    def died(path: Path) -> list[PageInfo]:
        raise ProcessDiedError(f"{path.name}: its PDF size process died")

    with pytest.raises(RejectedError) as e:
        Intake(s.spool, s.queue, s.store, describe=died).accept([upload], None, 0)
    assert str(e.value) == f"{name}: unreadable (its PDF size process died)"


def test_a_file_name_no_file_can_have_is_refused(tmp_path: Path) -> None:
    s = Server(tmp_path)
    for name in ("a\0.png", "n" * 252 + ".png"):
        with pytest.raises(RejectedError) as e:
            s.intake.accept([Upload(name, io.BytesIO(png()))], None, 0)
        assert e.value.status == 400
    assert s.post("n" * 251 + ".png").status_code == 202


def test_a_job_follows_the_node_events_and_its_files_go_when_it_is_forgotten(
    tmp_path: Path,
) -> None:
    s = Server(tmp_path)
    s.post("a.png", job="j1")
    [job] = s.queue.poll(0)
    s.event(Ev.JOB_ARRIVED, job="j1", pages=1, deadline_ns=job.deadline_ns)
    assert s.http.get("/jobs/j1/result").status_code == 409
    doc = PageDocument("# a", ())
    s.store.on_page(PageOutputs(job.pages[0], {}, {}), doc)
    s.event(Ev.PAGE_DONE, job="j1", page="j1-p0", latency_ns=1)
    s.event(Ev.JOB_DONE, job="j1", latency_ns=3 * NS_PER_S, on_time=True)
    status = s.http.get("/jobs/j1").json()
    assert status["state"] == "done" and status["on_time"] and status["latency_s"] == 3
    result = s.http.get("/jobs/j1/result").json()
    assert result["pages"] == [
        {"index": 0, "width": 30, "height": 20, "markdown": "# a", "blocks": []}
    ]
    assert len(list((tmp_path / "spool").iterdir())) == 1  # they can still be looked at
    assert s.http.get("/jobs").json() == {"queued": 0, "running": 0, "done": 1, "failed": 0}
    assert s.http.delete("/jobs/j1").status_code == 204
    assert s.http.get("/jobs/j1").status_code == 404
    assert not list((tmp_path / "spool").iterdir())


def test_a_failed_job_has_no_result_and_a_running_one_cannot_be_forgotten(
    tmp_path: Path,
) -> None:
    s = Server(tmp_path)
    s.post("a.png", job="j1")
    s.event(Ev.JOB_ARRIVED, job="j1", pages=1, deadline_ns=0)
    assert s.http.delete("/jobs/j1").status_code == 409
    s.event(Ev.JOB_FAILED, job="j1", latency_ns=1, reason="boom")
    r = s.http.get("/jobs/j1/result")
    assert r.status_code == 410 and r.json()["reason"] == "boom"


def test_a_server_that_is_draining_takes_no_jobs(tmp_path: Path) -> None:
    s = Server(tmp_path)
    s.queue.close()
    assert s.post("a.png", job="j1").status_code == 503
    # nothing is left behind: not in the store, not in the spool
    assert s.http.get("/jobs/j1").status_code == 404
    assert not list((tmp_path / "spool").iterdir())


def test_every_answered_request_is_reported_with_its_route_template(tmp_path: Path) -> None:
    s = Server(tmp_path)
    seen: list[Answered] = []
    http = TestClient(s.app(on_request=seen.append))
    http.post("/jobs", params={"id": "j1"}, files=[("file", ("a.png", png(), "image/png"))])
    http.get("/jobs/j1")
    http.get("/jobs/nope")
    http.get("/no/such/path")
    got = [(a.route, a.method, a.path, a.status) for a in seen]
    assert got == [
        ("/jobs", "POST", "/jobs?id=j1", 202),
        ("/jobs/{job}", "GET", "/jobs/j1", 200),
        ("/jobs/{job}", "GET", "/jobs/nope", 404),
        ("unmatched", "GET", "/no/such/path", 404),
    ]
    assert all(a.seconds >= 0 for a in seen)


def test_an_upload_that_breaks_off_is_the_client_s_doing(tmp_path: Path) -> None:
    server = Server(tmp_path)
    seen: list[Answered] = []

    async def gone() -> Message:
        return {"type": "http.disconnect"}

    async def nobody_reads(message: Message) -> None: ...

    headers = [(b"content-length", b"9"), (b"content-type", b"multipart/form-data; boundary=b")]
    scope = {"type": "http", "method": "POST", "path": "/jobs", "headers": headers,
             "query_string": b"id=j1"}  # fmt: skip

    async def upload() -> None:
        await server.app(on_request=seen.append)(scope, gone, nobody_reads)

    asyncio.run(upload())
    assert [a.status for a in seen] == [400]
    assert server.post("a.png", job="j1").status_code == 202  # and there was no such job


def test_a_page_and_its_figures_can_be_looked_at_until_the_job_is_forgotten(tmp_path: Path) -> None:
    s = Server(tmp_path)
    s.post("a.png", "b.png", job="j1")
    image, figure = "/jobs/j1/pages/1/image", f"/jobs/j1/pages/1/{figure_link(FIGURE)}"
    running = s.http.get(image)  # already while the job runs
    assert running.status_code == 200 and running.headers["content-type"] == "image/jpeg"
    assert PILImage.open(io.BytesIO(running.content)).size == (30, 20)
    s.done("j1", with_figure("a", b"on page 0"), with_figure("b", b"on page 1"))
    assert s.http.get(image).content == running.content
    assert s.http.get(figure).content == b"on page 1"
    [block] = s.http.get("/jobs/j1/result").json()["pages"][1]["blocks"]
    assert (block["role"], block["image"]) == ("figure", figure_link(FIGURE))

    for path in (image, figure):  # sent again only if the client has another version
        etag = s.http.get(path).headers["etag"]
        assert s.http.get(path, headers={"if-none-match": etag}).status_code == 304, path
    small = s.http.get(image, params={"px": 15})
    assert PILImage.open(io.BytesIO(small.content)).size == (15, 10)
    assert small.headers["etag"] != s.http.get(image).headers["etag"]
    for px in ("0", "1801", "x", "", "9" * 5000):
        assert s.http.get(image, params={"px": px}).status_code == 400, px
    for wrong in (
        f"/jobs/j1/pages/{'9' * 5000}/image",
        f"/jobs/j1/pages/{'9' * 5000}/imgs/x",
        "/jobs/j1/pages/x/image",
        "/jobs/j1/pages/2/image",
        "/jobs/no/pages/0/image",
        "/jobs/j1/pages/1/imgs/x",
    ):
        assert s.http.get(wrong).status_code == 404, wrong
    old = s.http.get(image).headers["etag"]
    s.http.delete("/jobs/j1")
    assert s.http.get(image).status_code == s.http.get(figure).status_code == 404
    again = Server(tmp_path / "2")  # the server started again, and another document in it
    again.post("c.png", "d.png", job="j1")
    assert again.http.get(image, headers={"if-none-match": old}).status_code == 200


def test_a_job_can_be_downloaded_with_its_figures(tmp_path: Path) -> None:
    s = Server(tmp_path)
    s.post("a.png", "b.png", job="j1")
    assert s.http.get("/jobs/j1/archive").status_code == 409
    s.done("j1", with_figure("one", b"first"), with_figure("two", b"second"))
    r = s.http.get("/jobs/j1/archive")
    assert r.headers["content-disposition"] == "attachment; filename*=UTF-8''j1.zip"
    with zipfile.ZipFile(io.BytesIO(r.content)) as archive:
        files = {name: archive.read(name) for name in archive.namelist()}
    # both pages have a figure of this name
    assert files.pop("j1.md").decode() == (
        f'one <img src="imgs/0/{FIGURE}" />\n\ntwo <img src="imgs/1/{FIGURE}" />\n'
    )
    assert files == {f"imgs/0/{FIGURE}": b"first", f"imgs/1/{FIGURE}": b"second"}

    s.post("Báo cáo.png", job="j2")  # one file: the archive is named after it
    s.done("j2", PageDocument("x", ()))
    disposition = s.http.get("/jobs/j2/archive").headers["content-disposition"]
    assert disposition == "attachment; filename*=UTF-8''B%C3%A1o%20c%C3%A1o.zip"
    s.post("a.png", job="j3")
    s.event(Ev.JOB_FAILED, job="j3", latency_ns=1, reason="boom")
    assert s.http.get("/jobs/j3/archive").status_code == 410
    assert s.http.get("/jobs/none/archive").status_code == 404


def test_the_latest_jobs_are_listed_newest_first(tmp_path: Path) -> None:
    s = Server(tmp_path)
    for n in range(3):
        s.post(f"{n}.png", "more.png", job=f"j{n}")
    body = s.http.get("/jobs", params={"last": 2}).json()
    assert body["queued"] == 3 and [j["job"] for j in body["jobs"]] == ["j2", "j1"]
    assert body["jobs"][0]["files"] == ["2.png", "more.png"]
    assert abs(body["jobs"][0]["submitted"] - time.time()) < 60
    assert "jobs" not in s.http.get("/jobs").json()
    for bad in ("x", "-1", "1001", "", "9" * 5000):
        assert s.http.get("/jobs", params={"last": bad}).status_code == 400, bad

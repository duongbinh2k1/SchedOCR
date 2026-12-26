"""``schedocr serve`` as a process (fake runtime, no GPU): signals and the drain."""

from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import cv2
import httpx
import numpy as np
import pymupdf
import pytest

import fakes
from helpers import profile
from schedocr.config.loader import save_profiles
from schedocr.core.kinds import TaskKind
from schedocr.core.profile import ProfileSet


def _free_port() -> int:
    with socket.create_server(("127.0.0.1", 0)) as s:
        return int(s.getsockname()[1])


def _start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *extra: str, workflow: str = "ppstructure-fake"
) -> tuple[subprocess.Popen[bytes], str]:
    path = [str(Path(fakes.__file__).parent), *filter(None, [os.environ.get("PYTHONPATH")])]
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(path))
    catalog = fakes.fake_catalog(tmp_path / "models.yaml", workflow=workflow)
    profiles = tmp_path / "profile.yaml"
    save_profiles(ProfileSet("fake", 50, [profile(k, "fake") for k in TaskKind]), profiles, "t")
    port = _free_port()
    cmd = [
        sys.executable, "-m", "schedocr.cli", "serve", "--port", str(port),
        "--catalog", str(catalog), "--profile", str(profiles), "--budget-gib", "1",
        "--assembly-processes", "1", "--plugin", "fakes",
        "--exit-with-parent", *extra,
    ]  # fmt: skip
    proc = subprocess.Popen(cmd, start_new_session=True)
    url = f"http://127.0.0.1:{port}"
    give_up = time.monotonic() + 60
    while time.monotonic() < give_up and proc.poll() is None:
        try:
            if httpx.get(f"{url}/ready").status_code == 200:
                return proc, url
        except httpx.TransportError:
            pass
        time.sleep(0.2)
    proc.kill()
    raise TimeoutError("the server did not get ready")


def test_after_draining_the_server_waits_until_results_are_fetched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    image = tmp_path / "a.png"
    cv2.imwrite(str(image), np.full((200, 300, 3), 255, np.uint8))
    proc, url = _start(tmp_path, monkeypatch)
    try:
        with image.open("rb") as f:
            r = httpx.post(f"{url}/jobs?id=j0", files={"file": ("a.png", f, "image/png")})
        assert r.status_code == 202
        proc.send_signal(signal.SIGTERM)  # drain: finish j0, take no more
        give_up = time.monotonic() + 30
        while httpx.get(f"{url}/jobs/j0").json()["state"] != "done":
            assert time.monotonic() < give_up
            time.sleep(0.1)
        time.sleep(1)
        assert proc.poll() is None, "the server stopped before j0's result was fetched"
        assert httpx.get(f"{url}/jobs/j0/result").status_code == 200
        assert proc.wait(10) == 0
    finally:
        if proc.poll() is None:
            proc.kill()


def test_ctrl_c_drains_without_killing_the_workers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    image = tmp_path / "a.png"
    cv2.imwrite(str(image), np.full((200, 300, 3), 255, np.uint8))
    events = tmp_path / "events.jsonl"
    # its page takes 2 s to assemble: the job is still in flight when the signal comes
    args = ("--events", str(events), "--out", str(tmp_path / "o"), "--plugin", "failing_assembly")
    proc, url = _start(tmp_path, monkeypatch, *args, workflow="ppstructure-slow")
    try:
        origin = httpx.get(f"{url}/info").json()["clock_origin_ns"]
        with image.open("rb") as f:
            r = httpx.post(f"{url}/jobs?id=j0", files={"file": ("a.png", f, "image/png")})
        assert r.status_code == 202
        signalled_ns = time.monotonic_ns() - origin
        os.killpg(proc.pid, signal.SIGINT)  # a terminal's Ctrl-C: the whole process group
        assert proc.wait(30) == 0
    finally:
        if proc.poll() is None:
            proc.kill()
    lines = [json.loads(line) for line in events.read_text().splitlines()]
    [done] = [e for e in lines if e["ev"] == "job_done"]
    assert done["ts_ns"] > signalled_ns  # it was finished after the signal
    assert not any(e["ev"] == "worker_died" for e in lines)


def test_the_deadline_rule_can_be_set(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    image = tmp_path / "a.png"
    cv2.imwrite(str(image), np.full((200, 300, 3), 255, np.uint8))
    slo = ("--slo-base-s", "2", "--slo-per-page-s", "1.5", "--out", str(tmp_path / "o"))
    proc, url = _start(tmp_path, monkeypatch, *slo)
    try:
        assert httpx.get(f"{url}/info").json()["slo"] == {"base_s": 2.0, "per_page_s": 1.5}
        with image.open("rb") as f:
            r = httpx.post(f"{url}/jobs?id=j0", files={"file": ("a.png", f, "image/png")})
        assert r.json()["deadline_in_s"] == 3.5  # 2 + 1.5 x 1 page
        proc.send_signal(signal.SIGTERM)
        assert proc.wait(30) == 0
    finally:
        if proc.poll() is None:
            proc.kill()


def test_a_spool_folder_can_be_given_again_and_is_left_empty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, image = cv2.imencode(".png", np.full((200, 300, 3), 255, np.uint8))
    pdf = pymupdf.open()
    pdf.new_page(width=150, height=100)
    spool = tmp_path / "spool"
    # a server, and another one after it
    for name, data in (("a.png", image.tobytes()), ("a.pdf", pdf.tobytes())):
        proc, url = _start(
            tmp_path, monkeypatch, "--spool", str(spool), "--out", str(tmp_path / f"out-{name}")
        )
        try:
            files = {"file": (name, data)}
            assert httpx.post(f"{url}/jobs?id=j0", files=files).status_code == 202
            give_up = time.monotonic() + 30
            while httpx.get(f"{url}/jobs/j0").json()["state"] != "done":
                assert time.monotonic() < give_up
                time.sleep(0.1)
            page = httpx.get(f"{url}/jobs/j0/pages/0/image", timeout=30)  # drawn from its files
            assert page.status_code == 200 and page.content[:2] == b"\xff\xd8"
            assert len(list(spool.iterdir())) == 1
            proc.send_signal(signal.SIGTERM)
            assert proc.wait(30) == 0
        finally:
            if proc.poll() is None:
                proc.kill()
        assert not list(spool.iterdir())

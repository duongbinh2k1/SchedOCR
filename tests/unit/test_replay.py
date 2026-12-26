"""A trace replayed end to end with fake models in real worker and assembly processes."""

from __future__ import annotations

import itertools
import json
import os
import subprocess
from dataclasses import fields
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

import fakes
from helpers import profile
from schedocr.config.loader import save_profiles
from schedocr.core.events import Ev
from schedocr.core.kinds import TaskKind
from schedocr.core.profile import ProfileSet
from schedocr.core.units import GIB
from schedocr.eventlog import read_events
from schedocr.node.build import NodeConfig
from schedocr.planner.policies import BASELINES
from schedocr.runtime.budget import outside_allocator
from schedocr_bench import replay as replay_module
from schedocr_bench.replay import RunConfig, replay, scrapes_in, serve_command
from schedocr_bench.trace import Trace, TraceJob, TracePage

A = TracePage("a.png", 300, 200)


def test_a_trace_is_replayed_into_a_result_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # the server is a fresh process: it finds the fake plugins on the path
    path = [str(Path(fakes.__file__).parent), *filter(None, [os.environ.get("PYTHONPATH")])]
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(path))
    images = tmp_path / "images"
    images.mkdir()
    for name in ("a", "b"):
        cv2.imwrite(str(images / f"{name}.png"), np.full((200, 300, 3), 255, np.uint8))
    trace = Trace(
        (
            TraceJob("j0", 0, (A,)),
            TraceJob(
                "j1", 1_000_000_000, (TracePage("a.png", 300, 200), TracePage("b.png", 300, 200))
            ),
        ),
        {"kind": "test"},
    )
    catalog = fakes.fake_catalog(tmp_path / "models.yaml", workflow="ppstructure-fake")
    profiles = tmp_path / "profile.yaml"
    save_profiles(ProfileSet("fake", 50, [profile(k, "fake") for k in TaskKind]), profiles, "t")
    out = tmp_path / "run"
    node = NodeConfig(
        catalog=catalog,
        profile=profiles,
        budget_bytes=GIB,
        workers=2,
        switches=BASELINES["B1"],
        runtime="fake",
        plugins=("fakes",),
        assembly_processes=1,
    )
    cfg = RunConfig(node, out=out, pages_root=images, watch_memory=False)
    assert replay(trace, cfg) == []

    assert [e["job"] for e in read_events(out / "events.jsonl", Ev.JOB_DONE)] == ["j0", "j1"]
    written = sorted(str(p.relative_to(out / "pages")) for p in (out / "pages").rglob("*.md"))
    assert written == ["j0/a.md", "j1/a.md", "j1/b.md"]
    docs = [json.loads(line) for line in (out / "documents.jsonl").read_text().splitlines()]
    assert sorted(d["page"] for d in docs) == ["j0-p0", "j1-p0", "j1-p1"]
    config = json.loads((out / "config.json").read_text())
    assert config["workers"] == 2 and config["trace"] == {"kind": "test"}
    # the budget split as the server applied it
    assert config["server"]["outside_allocator_bytes"] == outside_allocator(50)
    assert config["server"]["allocator_limit_bytes"] == GIB - outside_allocator(50)
    assert config["metrics_scrapes"] == 0  # nothing scraped this run

    sent = [json.loads(line) for line in (out / "client.jsonl").read_text().splitlines()]
    assert [s["status"] for s in sent] == [202, 202]
    # the arrivals the server stamped keep the trace's spacing (1 s)
    arrived = [e["arrival_ns"] for e in read_events(out / "events.jsonl", Ev.JOB_ARRIVED)]
    assert len(arrived) == 2 and 0.9e9 < arrived[1] - arrived[0] < 1.4e9
    with pytest.raises(FileExistsError, match="already holds a run"):
        replay(trace, cfg)


def test_scrapes_of_the_metrics_are_counted_from_the_server_s_own_counter() -> None:
    text = "\n".join([
        "# TYPE schedocr_http_requests_total counter",
        'schedocr_http_requests_total{method="GET",route="/metrics",status="200"} 7.0',
        'schedocr_http_requests_total{method="GET",route="/metrics",status="500"} 1.0',
        'schedocr_http_requests_total{method="GET",route="/info",status="200"} 3.0',
        'schedocr_http_requests_created{method="GET",route="/metrics",status="200"} 1.7e9',
    ])  # fmt: skip
    assert scrapes_in(text) == 8


def test_every_node_setting_reaches_the_server(tmp_path: Path) -> None:
    """The bench records its NodeConfig; each field must also be passed to ``serve``."""
    node = NodeConfig(
        catalog=Path("c.yaml"),
        profile=Path("p.yaml"),
        budget_bytes=3 * GIB,
        workers=3,
        switches={"order": "fifo"},
        assembly_processes=5,
        device_index=7,
        model_dir=Path("mdir"),
        runtime="rt",
        plugins=("plug",),
    )
    cmd = serve_command(RunConfig(node, out=tmp_path, pages_root=tmp_path), 1)
    args = dict(itertools.pairwise(cmd))
    passed = {
        "catalog": args["--catalog"] == "c.yaml",
        "profile": args["--profile"] == "p.yaml",
        "budget_bytes": args["--budget-gib"] == "3.0",
        "workers": args["--workers"] == "3",
        "switches": args["--set"] == "order=fifo",
        "assembly_processes": args["--assembly-processes"] == "5",
        "device_index": args["--device"] == "7",
        "model_dir": args["--model-dir"] == "mdir",
        "runtime": args["--runtime"] == "rt",
        "plugins": args["--plugin"] == "plug",
    }
    assert passed == {f.name: True for f in fields(NodeConfig)}


def test_the_client_gives_up_on_a_server_where_no_job_ends(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    from schedocr_bench import client

    class Stuck(BaseHTTPRequestHandler):  # accepts jobs, never ends one
        def _answer(self, status: int, body: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            self._answer(200, b'{"done": 0, "failed": 0}')

        def do_POST(self) -> None:
            self.rfile.read(int(self.headers["Content-Length"]))
            self._answer(202, b"{}")

        def log_message(self, *args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Stuck)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(client, "SILENT_S", 1.0)
    cv2.imwrite(str(tmp_path / "a.png"), np.full((200, 300, 3), 255, np.uint8))
    trace = Trace((TraceJob("j0", 0, (A,)),), {"kind": "test"})
    try:
        with pytest.raises(client.ServerStuckError):
            asyncio.run(client.play(trace, tmp_path, f"http://127.0.0.1:{server.server_port}"))
    finally:
        server.shutdown()


def test_a_server_that_exits_with_an_error_keeps_the_run_out_of_the_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from contextlib import ExitStack, nullcontext

    from schedocr_bench import client

    async def play(*_: object) -> client.Played:
        return client.Played(0, [])

    def answer(url: str, **_: object) -> SimpleNamespace:
        return SimpleNamespace(json=lambda: {"clock_origin_ns": 0}, text="")

    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "events.jsonl").write_text("")
    monkeypatch.setattr(replay_module, "_wait_ready", lambda *_: None)
    monkeypatch.setattr("httpx.get", answer)
    monkeypatch.setattr(client, "play", play)
    for code, said in ((0, []), (3, ["the server exited with 3 (server.log)"])):
        server = SimpleNamespace(poll=lambda: None, terminate=lambda: None,
                                 wait=lambda timeout=None, code=code: code)  # fmt: skip
        monkeypatch.setattr(replay_module, "_server", lambda *_, s=server: nullcontext(s))
        cfg = SimpleNamespace(out=tmp_path, pages_root=tmp_path, port=0)
        with ExitStack() as stack:
            found = replay_module._serve_and_play(stack, Trace((), {}), cfg)  # type: ignore[arg-type]
        assert found == said


class FakeServer:
    """A server process that records how it was stopped."""

    def __init__(self) -> None:
        self.killed = False

    def poll(self) -> int | None:
        return -9 if self.killed else None

    def terminate(self) -> None:
        pytest.fail("a signal: the server would finish its jobs before exiting")

    def wait(self, timeout: float | None = None) -> int:
        assert self.killed
        return -9

    def kill(self) -> None:
        self.killed = True


def test_a_run_given_up_stops_its_server_without_draining(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    servers: list[FakeServer] = []

    def start(*args: object, **kwargs: object) -> FakeServer:
        servers.append(FakeServer())
        return servers[-1]

    monkeypatch.setattr(replay_module, "serve_command", lambda cfg, port: ["schedocr"])
    monkeypatch.setattr(subprocess, "Popen", start)
    cfg = SimpleNamespace(out=tmp_path)
    with pytest.raises(KeyboardInterrupt), replay_module._server(cfg, 0):  # type: ignore[arg-type]
        raise KeyboardInterrupt
    assert servers[0].killed

"""A trace replayed end to end with fake models in real worker and assembly processes."""

from __future__ import annotations

import json
from pathlib import Path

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
from schedocr_bench.replay import RunConfig, replay, replay_in_process
from schedocr_bench.trace import Trace, TraceJob, TracePage

A = TracePage("a.png", 300, 200)


@pytest.mark.parametrize("over_http", [True, False])
def test_a_trace_is_replayed_into_a_result_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, over_http: bool
) -> None:
    # the server is a fresh process: it finds the fake plugins on the path
    monkeypatch.setenv("PYTHONPATH", str(Path(fakes.__file__).parent))
    images = tmp_path / "images"
    images.mkdir()
    for name in ("a", "b"):
        cv2.imwrite(str(images / f"{name}.png"), np.full((200, 300, 3), 255, np.uint8))
    trace = Trace(
        (
            TraceJob("j0", 0, (A,)),
            TraceJob(
                "j1", 10_000_000, (TracePage("a.png", 300, 200), TracePage("b.png", 300, 200))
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
    run = replay if over_http else replay_in_process
    assert run(trace, cfg) == []

    assert [e["job"] for e in read_events(out / "events.jsonl", Ev.JOB_DONE)] == ["j0", "j1"]
    written = sorted(str(p.relative_to(out / "pages")) for p in (out / "pages").rglob("*.md"))
    assert written == ["j0/a.md", "j1/a.md", "j1/b.md"]
    docs = [json.loads(line) for line in (out / "documents.jsonl").read_text().splitlines()]
    assert sorted(d["page"] for d in docs) == ["j0-p0", "j1-p0", "j1-p1"]
    config = json.loads((out / "config.json").read_text())
    assert config["workers"] == 2 and config["trace"] == {"kind": "test"}

    if over_http:
        sent = [json.loads(line) for line in (out / "client.jsonl").read_text().splitlines()]
        assert [s["status"] for s in sent] == [202, 202]
        # the arrivals the server stamped keep the trace's spacing (10 ms)
        arrived = [e["arrival_ns"] for e in read_events(out / "events.jsonl", Ev.JOB_ARRIVED)]
        assert len(arrived) == 2 and arrived[1] - arrived[0] > 5_000_000
    with pytest.raises(FileExistsError, match="already holds a run"):
        run(trace, cfg)

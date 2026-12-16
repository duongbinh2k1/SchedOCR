"""The PaddleX serving baseline replays a trace first come first served (no GPU: the
pipeline is a stand-in)."""

from __future__ import annotations

import sys
import time
import types
from pathlib import Path
from typing import Any

import pytest

from schedocr.bench.metrics import run_metrics
from schedocr.bench.paddlex_serving import serve_trace
from schedocr.bench.trace import Trace, TraceJob, TracePage
from schedocr.config.loader import load_catalog
from schedocr.core.units import GIB
from schedocr.runtime.budget import BudgetSplit

MS = 1_000_000
PAGE_S = 0.05


CALLS: list[str] = []  # pages the stand-in pipeline was given


class FakePipeline:
    def __init__(self, **options: Any) -> None:
        assert options["layout_detection_model_name"]

    def predict(self, path: str, **options: Any) -> list[Any]:
        CALLS.append(Path(path).name)
        if "broken" in path:
            raise MemoryError("out of memory")
        time.sleep(PAGE_S)
        return [types.SimpleNamespace(markdown={"markdown_texts": f"# {Path(path).stem}"})]


def test_jobs_are_served_one_at_a_time_in_arrival_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "paddleocr", types.SimpleNamespace(PPStructureV3=FakePipeline))
    CALLS.clear()
    trace = Trace((
        TraceJob("b", 10 * MS, (TracePage("b0.png", 10, 10), TracePage("b1.png", 10, 10))),
        TraceJob("a", 0, (TracePage("a0.png", 10, 10),)),
        TraceJob("c", 20 * MS, (TracePage("broken.png", 10, 10),)),
    ))  # fmt: skip
    out = tmp_path / "run"
    catalog, budget = load_catalog(Path("configs/models.yaml")), BudgetSplit(4 * GIB, 0)
    serve_trace(trace, tmp_path, catalog, budget, out)
    assert CALLS == ["a0.png", "a0.png", "b0.png", "b1.png", "broken.png"]  # warm-up
    assert sorted(p.name for p in (out / "pages").iterdir()) == ["a0.md", "b0.md", "b1.md"]
    m = run_metrics(out)
    assert (m.jobs, m.jobs_done, m.jobs_failed) == (3, 2, 1)
    assert m.on_time_rate == pytest.approx(2 / 3)
    with pytest.raises(FileExistsError):
        serve_trace(trace, tmp_path, catalog, budget, out)

from __future__ import annotations

import json
import statistics
from pathlib import Path

import pytest

from schedocr.core.units import NS_PER_S
from schedocr_bench.dataset import DatasetPage, Mix, load_pages, select
from schedocr_bench.trace import (
    JobShape,
    each_page_once,
    poisson,
    read_trace,
    write_trace,
)

POOL = [DatasetPage(f"p{i}.png", 100 + i, 200, formulas=i % 4) for i in range(12)]


def test_pages_are_classified_into_mixes(tmp_path: Path) -> None:
    def record(name: str, cats: list[str]) -> dict[str, object]:
        info = {
            "image_path": name,
            "width": 10,
            "height": 20,
            "page_attribute": {"data_source": "book"},
        }
        return {"page_info": info, "layout_dets": [{"category_type": c} for c in cats]}

    records = [
        record("text.png", ["text_block", "title"]),
        record("formulas.png", ["equation_isolated"] * 3),
        record("table.png", ["table", "equation_isolated"]),
    ]
    (tmp_path / "OmniDocBench.json").write_text(json.dumps(records))
    pages = load_pages(tmp_path)
    assert [p.image for p in select(pages, Mix.FORMULA)] == ["formulas.png"]
    assert len(select(pages, Mix.MIXED)) == 3
    assert pages[2].formulas == 1


def test_a_poisson_trace_offers_the_requested_load() -> None:
    t = poisson(POOL, jobs=2000, pages_per_s=0.5, seed=1)
    span_s = t.jobs[-1].at_ns / NS_PER_S
    assert t.pages / span_s == pytest.approx(0.5, rel=1e-6)
    for seed in range(5):  # a short trace too, whatever sizes it happens to draw
        short = poisson(POOL, jobs=15, pages_per_s=0.4, seed=seed)
        assert short.pages / (short.jobs[-1].at_ns / NS_PER_S) == pytest.approx(0.4, rel=1e-6)
    sizes = [len(j.pages) for j in t.jobs]
    assert sum(s <= 2 for s in sizes) / len(sizes) == pytest.approx(0.7, abs=0.03)
    assert max(sizes) <= 46 and statistics.mean(sizes) == pytest.approx(JobShape().mean_pages, 0.1)
    assert poisson(POOL, 2000, 0.5, seed=1) == t  # seeded


def test_each_page_once_has_every_page_in_a_one_page_job() -> None:
    t = each_page_once(POOL, pages_per_s=2.0, seed=0)
    assert sorted(j.pages[0].path for j in t.jobs) == sorted(p.image for p in POOL)
    assert all(len(j.pages) == 1 for j in t.jobs)


def test_a_trace_survives_a_round_trip(tmp_path: Path) -> None:
    t = poisson(POOL, jobs=20, pages_per_s=1.0, seed=3, meta={"mix": "mixed"})
    write_trace(t, tmp_path / "t.jsonl")
    back = read_trace(tmp_path / "t.jsonl")
    assert back.meta["mix"] == "mixed" and back.meta["seed"] == 3
    assert [j.job for j in back.jobs] == [j.job for j in t.jobs]
    assert [j.pages for j in back.jobs] == [j.pages for j in t.jobs]
    assert all(abs(a.at_ns - b.at_ns) <= 1 for a, b in zip(back.jobs, t.jobs, strict=True))


def test_a_trace_is_never_replaced_by_another(tmp_path: Path) -> None:
    t = poisson(POOL, jobs=5, pages_per_s=1.0, seed=3)
    write_trace(t, tmp_path / "t.jsonl")
    write_trace(t, tmp_path / "t.jsonl")  # made again, the same
    before = (tmp_path / "t.jsonl").read_text()
    with pytest.raises(FileExistsError, match="another trace"):
        write_trace(poisson(POOL, jobs=5, pages_per_s=1.0, seed=4), tmp_path / "t.jsonl")
    assert (tmp_path / "t.jsonl").read_text() == before


def test_bad_traces_are_refused(tmp_path: Path) -> None:
    path = tmp_path / "t.jsonl"
    path.write_text('{"job": "a", "at_s": 0, "pages": []}\n')
    with pytest.raises(ValueError, match="at least one page"):
        read_trace(path)
    with pytest.raises(ValueError):
        poisson([], 1, 1.0, 0)

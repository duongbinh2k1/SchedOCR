"""OmniDocBench as a page pool for traces (04-experiments §4.4)."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

ANNOTATIONS = "OmniDocBench.json"
IMAGES = "images"
FORMULA_CATEGORY = "equation_isolated"
TABLE_CATEGORY = "table"
FORMULA_HEAVY_MIN = 3


class Mix(StrEnum):
    """Which pages a trace draws from."""

    MIXED = "mixed"  # every page: the dataset's natural distribution
    TEXT = "text"  # no formula, no table
    FORMULA = "formula"  # at least FORMULA_HEAVY_MIN displayed formulas


@dataclass(frozen=True, slots=True)
class DatasetPage:
    image: str  # relative to the dataset's images directory
    width: int
    height: int
    source: str  # the document type (book, newspaper, ...)
    formulas: int
    tables: int

    def in_mix(self, mix: Mix) -> bool:
        match mix:
            case Mix.MIXED:
                return True
            case Mix.TEXT:
                return self.formulas == 0 and self.tables == 0
            case Mix.FORMULA:
                return self.formulas >= FORMULA_HEAVY_MIN


def load_pages(root: Path) -> list[DatasetPage]:
    """Every annotated page, in annotation order."""
    with (root / ANNOTATIONS).open(encoding="utf-8") as f:
        records = json.load(f)
    pages = []
    for r in records:
        info = r["page_info"]
        categories = [d["category_type"] for d in r["layout_dets"]]
        pages.append(
            DatasetPage(
                image=info["image_path"],
                width=int(info["width"]),
                height=int(info["height"]),
                source=info["page_attribute"]["data_source"],
                formulas=categories.count(FORMULA_CATEGORY),
                tables=categories.count(TABLE_CATEGORY),
            )
        )
    return pages


def select(pages: Sequence[DatasetPage], mix: Mix) -> list[DatasetPage]:
    chosen = [p for p in pages if p.in_mix(mix)]
    if not chosen:
        raise ValueError(f"no page in the {mix} mix")
    return chosen

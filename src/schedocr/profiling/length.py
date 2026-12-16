"""Fitting output-length models (03-design §3.8) from the inputs that runs logged.

Every ``batch_done`` of an autoregressive model lists its inputs as
``[width, height, hints, output_tokens]``; the model is least squares on log(tokens).
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from schedocr.core.events import Ev
from schedocr.core.profile import OutputModel, length_features
from schedocr.eventlog import read_events


@dataclass(frozen=True, slots=True)
class Item:
    width: int
    height: int
    hints: Mapping[str, float]
    tokens: int


@dataclass(frozen=True, slots=True)
class LengthFit:
    model: OutputModel
    items: int
    spearman: float  # rank correlation of predictions with true lengths (held-out)
    median_rel_err: float  # held-out


def logged_items(runs: Iterable[Path], model: str) -> list[Item]:
    items = []
    for run in runs:
        for e in read_events(run / "events.jsonl", Ev.BATCH_DONE):
            if e["model"] == model:
                items += [
                    Item(int(w), int(h), dict(hints), int(n))
                    for w, h, hints, n in e.get("items", [])
                ]
    return items


def fit_length(items: Sequence[Item], holdout: float = 0.3, seed: int = 0) -> LengthFit:
    """Least squares on log tokens; quality measured on a held-out share, the model refit on
    everything."""
    usable = [i for i in items if i.tokens > 0]
    if len(usable) < 20:
        raise ValueError(f"{len(usable)} inputs: too few to fit an output-length model")
    names = sorted({n for i in usable for n in length_features(i.width, i.height, i.hints)})
    x = np.array([[1.0] + [_feature(i, n) for n in names] for i in usable])
    y = np.log([i.tokens for i in usable])
    order = np.random.default_rng(seed).permutation(len(usable))
    test, train = order[: int(len(order) * holdout)], order[int(len(order) * holdout) :]
    coef = np.linalg.lstsq(x[train], y[train], rcond=None)[0]
    pred = np.exp(x[test] @ coef)
    true = np.exp(y[test])
    full = np.linalg.lstsq(x, y, rcond=None)[0]
    model = OutputModel(float(full[0]), {n: float(c) for n, c in zip(names, full[1:], strict=True)})
    return LengthFit(
        model, len(usable), _spearman(pred, true), float(np.median(abs(pred - true) / true))
    )


def _feature(item: Item, name: str) -> float:
    return length_features(item.width, item.height, item.hints).get(name, 0.0)


def _spearman(a: Any, b: Any) -> float:
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    r = np.corrcoef(ra, rb)[0, 1]
    return float(r) if not math.isnan(r) else 0.0

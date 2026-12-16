"""Fitting the linear cost model (03-design §3.3) to measured samples. Pure."""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

# A larger batch is worth it only if it raises throughput by at least this factor.
MIN_BATCH_GAIN = 1.05


@dataclass(frozen=True, slots=True)
class CostFit:
    """``cost = base + per_item * n + per_px * batch_px + per_out * max_out``, all >= 0."""

    base: float
    per_item: float
    per_px: float
    per_out: float
    r2: float
    rel_err: float  # median |predicted - measured| / measured over the samples

    def __call__(self, n: float, batch_px: float, max_out: float = 0.0) -> float:
        return self.base + self.per_item * n + self.per_px * batch_px + self.per_out * max_out


def fit_cost(
    n: Sequence[float],
    batch_px: Sequence[float],
    max_out: Sequence[float],
    cost: Sequence[float],
    *,
    use_out: bool,
) -> CostFit:
    """Non-negative least squares on *relative* error: costs span orders of magnitude, and
    plain squared error would let the largest batch decide the fit. Every subset of the terms
    is solved and the best one with no negative coefficient wins (at most four unknowns, so
    exhaustive search is cheap and exact). The weighted mean alone is always a fallback."""
    y = np.asarray(cost, dtype=np.float64)
    if len(y) == 0:
        raise ValueError("no samples")
    if (y <= 0).any():
        raise ValueError("costs must be positive")
    w = 1.0 / y
    columns = {
        "base": np.ones_like(y),
        "n": np.asarray(n, dtype=np.float64),
        "px": np.asarray(batch_px, dtype=np.float64),
        "out": np.asarray(max_out, dtype=np.float64),
    }
    terms = ["base", "n", "px", *(["out"] if use_out else [])]
    mean = float((w * w * y).sum() / (w * w).sum())  # minimises sum(((y - c) / y) ** 2)
    best_sse, best = _rel_sse(y, np.full_like(y, mean)), {"base": mean}
    best_pred = np.full_like(y, mean)
    for k in range(1, len(terms) + 1):
        for subset in itertools.combinations(terms, k):
            x = np.column_stack([columns[c] for c in subset])
            solution, *_ = np.linalg.lstsq(x * w[:, None], y * w, rcond=None)
            if (solution < 0).any():
                continue
            pred = x @ solution
            sse = _rel_sse(y, pred)
            if sse < best_sse:
                best_sse, best = sse, dict(zip(subset, map(float, solution), strict=True))
                best_pred = pred
    total = float(((y - y.mean()) ** 2).sum())
    residual = float(((y - best_pred) ** 2).sum())
    return CostFit(
        base=best.get("base", 0.0),
        per_item=best.get("n", 0.0),
        per_px=best.get("px", 0.0),
        per_out=best.get("out", 0.0),
        r2=1.0 - residual / total if total > 0 else 1.0,
        rel_err=float(np.median(np.abs(best_pred - y) / y)),
    )


def _rel_sse(y: np.ndarray, pred: np.ndarray) -> float:
    return float((((y - pred) / y) ** 2).sum())


def pick_max_batch(run_time: CostFit, sizes: Sequence[int], item_px: float, item_out: float) -> int:
    """The largest batch size that still raises throughput by ``MIN_BATCH_GAIN`` over the
    previous size, for a typical input (``item_px`` pixels, ``item_out`` output steps).

    Taken from the fitted cost, not from raw samples: the sampled batches differ in inputs,
    and the longest output of a batch grows with its size, which would hide the gain."""
    if not sizes:
        raise ValueError("no batch sizes")
    best, prev_rate = min(sizes), 0.0
    for n in sorted(sizes):
        rate = n / max(run_time(n, n * item_px, item_out), 1e-12)
        if prev_rate and rate < prev_rate * MIN_BATCH_GAIN:
            break
        best, prev_rate = n, rate
    return best

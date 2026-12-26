"""What the planner must know about a model besides its costs: the adapter's spec."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class InputResize:
    """How a model resizes its inputs, which decides the padded size of a batch. ``max_side``
    scales the longer side down to at most this. ``height`` scales to this height, keeping the
    aspect ratio, with the width clamped to [``min_width``, ``max_width``]. With neither, inputs
    are used as they are."""

    max_side: int | None = None
    height: int | None = None
    min_width: int = 1
    max_width: int | None = None

    def __post_init__(self) -> None:
        if self.max_side is not None and self.height is not None:
            raise ValueError("resize by max_side or by height, not both")

    def resized(self, width: int, height: int) -> tuple[int, int]:
        if self.height is not None:
            w = max(self.min_width, math.ceil(width * self.height / max(1, height)))
            if self.max_width is not None:
                w = min(w, self.max_width)
            return w, self.height
        if self.max_side is not None and max(width, height) > self.max_side:
            scale = self.max_side / max(width, height)
            return max(1, round(width * scale)), max(1, round(height * scale))
        return width, height

    def batch_px(self, sizes: Sequence[tuple[int, int]]) -> int:
        """Pixels of a batch once every input is resized and padded to the largest."""
        if not sizes:
            return 0
        resized = [self.resized(w, h) for w, h in sizes]
        return len(sizes) * max(w for w, _ in resized) * max(h for _, h in resized)


@dataclass(frozen=True, slots=True)
class AdapterSpec:
    """Declared by each adapter; profiling copies it into the profile for the planner."""

    max_batch: int
    resize: InputResize = InputResize()
    # run time grows with the output (formula, table); the fixed placement sets these apart
    autoregressive: bool = False

    def __post_init__(self) -> None:
        if self.max_batch < 1:
            raise ValueError("max_batch must be >= 1")

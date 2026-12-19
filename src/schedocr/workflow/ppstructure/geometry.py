"""Sizes of text-line inputs, shared by the workflow (the planner's task sizes) and the
worker's crops (``inputs.crop_quad``), so the two cannot disagree."""

from __future__ import annotations

import numpy as np

from schedocr.core.contracts import Polygon

# PaddleOCR rotates a line crop this much taller than wide by 90° (vertical text).
VERTICAL_RATIO = 1.5


def quad_size(quad: Polygon) -> tuple[int, int]:
    """Width and height of the perspective crop of ``quad``: its longer opposite edges,
    measured in float32 as PaddleOCR's ``get_rotate_crop_image`` does."""
    if len(quad) != 4:
        raise ValueError(f"expected 4 points, got {len(quad)}")
    a, b, c, d = np.asarray(quad, dtype=np.float32)
    width = int(max(np.linalg.norm(a - b), np.linalg.norm(c - d)))
    height = int(max(np.linalg.norm(a - d), np.linalg.norm(b - c)))
    return width, height


def degenerate(quad: Polygon) -> bool:
    """The perspective crop of ``quad`` would be under a pixel wide or high."""
    return min(quad_size(quad)) < 1


def turned(width: int, height: int) -> bool:
    """A crop this size is vertical text: it is turned by 90° before recognition."""
    return height >= VERTICAL_RATIO * width


def line_input_size(quad: Polygon) -> tuple[int, int]:
    """Width and height of the text recognizer's input for the line: its perspective crop,
    turned by 90° when vertical."""
    width, height = quad_size(quad)
    return (height, width) if turned(width, height) else (width, height)

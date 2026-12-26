"""Sizes of text-line inputs, shared so that the planner's task sizes match the worker's crops."""

from __future__ import annotations

import numpy as np

from schedocr.core.contracts import Polygon

# PaddleOCR rotates a line crop this much taller than wide by 90° (vertical text).
VERTICAL_RATIO = 1.5


def quad_size(quad: Polygon) -> tuple[int, int]:
    """Width and height of the perspective crop of ``quad``: its longer opposite edges, in
    float32 as in PaddleOCR's ``get_rotate_crop_image``."""
    if len(quad) != 4:
        raise ValueError(f"expected 4 points, got {len(quad)}")
    a, b, c, d = np.asarray(quad, dtype=np.float32)
    width = int(max(np.linalg.norm(a - b), np.linalg.norm(c - d)))
    height = int(max(np.linalg.norm(a - d), np.linalg.norm(b - c)))
    return width, height


def degenerate(quad: Polygon) -> bool:
    return min(quad_size(quad)) < 1


def turned(width: int, height: int) -> bool:
    return height >= VERTICAL_RATIO * width


def line_input_size(quad: Polygon) -> tuple[int, int]:
    """Width and height of the recognizer's input: the perspective crop, turned if vertical."""
    width, height = quad_size(quad)
    return (height, width) if turned(width, height) else (width, height)

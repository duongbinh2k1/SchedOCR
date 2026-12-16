"""Model inputs cut from a page image: axis-aligned crops for regions, perspective crops for
text lines (as PaddleOCR does)."""

from __future__ import annotations

import cv2
import numpy as np

from schedocr.core.contracts import Box, Image, Polygon

# PaddleOCR rotates a line crop this much taller than wide by 90° (vertical text).
VERTICAL_RATIO = 1.5


def crop_box(page: Image, box: Box) -> Image:
    h, w = page.shape[:2]
    x0, y0, x1, y1 = max(0, box[0]), max(0, box[1]), min(w, box[2]), min(h, box[3])
    if x1 <= x0 or y1 <= y0:
        raise ValueError(f"box {box} is empty inside a {w}x{h} page")
    return np.ascontiguousarray(page[y0:y1, x0:x1])


def crop_quad(page: Image, quad: Polygon) -> Image:
    if len(quad) != 4:
        raise ValueError(f"expected 4 points, got {len(quad)}")
    pts = np.asarray(quad, dtype=np.float32)
    width = int(max(np.linalg.norm(pts[0] - pts[1]), np.linalg.norm(pts[2] - pts[3])))
    height = int(max(np.linalg.norm(pts[0] - pts[3]), np.linalg.norm(pts[1] - pts[2])))
    if width < 1 or height < 1:
        raise ValueError(f"quad {quad} is degenerate")
    target = np.array([[0, 0], [width, 0], [width, height], [0, height]], dtype=np.float32)
    warp = cv2.getPerspectiveTransform(pts, target)
    out = cv2.warpPerspective(
        page, warp, (width, height), borderMode=cv2.BORDER_REPLICATE, flags=cv2.INTER_CUBIC
    )
    if out.shape[0] >= VERTICAL_RATIO * out.shape[1]:
        out = np.rot90(out)
    return np.ascontiguousarray(out, dtype=np.uint8)

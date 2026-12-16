"""Model inputs cut from a page image: axis-aligned crops for regions, perspective crops for
text lines (as PaddleOCR does), with formula regions painted white where the reference
pipeline paints them."""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np

from schedocr.core.contracts import Box, Image, Polygon

# Margin kept around a line's bounding box when it is cut out before its perspective crop:
# cubic interpolation reads two pixels beyond the line.
QUAD_MARGIN = 3

# PaddleOCR rotates a line crop this much taller than wide by 90° (vertical text).
VERTICAL_RATIO = 1.5


def paint_white(image: Image, boxes: Sequence[Box], origin: tuple[int, int] = (0, 0)) -> Image:
    """A copy of ``image`` (whose top-left is ``origin`` in page pixels) with ``boxes`` (page
    pixels) painted white; ``image`` itself if no box touches it."""
    ox, oy = origin
    h, w = image.shape[:2]
    out = image
    for x0, y0, x1, y1 in boxes:
        bx0, by0 = max(0, x0 - ox), max(0, y0 - oy)
        bx1, by1 = min(w, x1 - ox), min(h, y1 - oy)
        if bx1 > bx0 and by1 > by0:
            if out is image:
                out = image.copy()
            out[by0:by1, bx0:bx1] = 255
    return out


def crop_box(page: Image, box: Box, mask: Sequence[Box] = ()) -> Image:
    h, w = page.shape[:2]
    x0, y0, x1, y1 = max(0, box[0]), max(0, box[1]), min(w, box[2]), min(h, box[3])
    if x1 <= x0 or y1 <= y0:
        raise ValueError(f"box {box} is empty inside a {w}x{h} page")
    crop = np.ascontiguousarray(page[y0:y1, x0:x1])
    return paint_white(crop, mask, (x0, y0)) if mask else crop


def crop_quad(page: Image, quad: Polygon, mask: Sequence[Box] = ()) -> Image:
    if mask:
        # paint the neighbourhood of the line only, not a copy of the whole page
        h, w = page.shape[:2]
        xs, ys = [x for x, _ in quad], [y for _, y in quad]
        x0, y0 = max(0, min(xs) - QUAD_MARGIN), max(0, min(ys) - QUAD_MARGIN)
        x1, y1 = min(w, max(xs) + QUAD_MARGIN + 1), min(h, max(ys) + QUAD_MARGIN + 1)
        part = paint_white(page[y0:y1, x0:x1], mask, (x0, y0))
        return crop_quad(part, tuple((x - x0, y - y0) for x, y in quad))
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


# Connected ink components smaller than this (pixels) are noise, not symbols.
MIN_COMPONENT_PX = 3


def ink_hints(page: Image, box: Box) -> tuple[tuple[str, float], ...]:
    """Cheap facts about the ink in a region: connected components (about the number of
    symbols, which a formula's output length follows closely) and the inked share."""
    crop = crop_box(page, box)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    _, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    _, _, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    components = int((stats[1:, cv2.CC_STAT_AREA] >= MIN_COMPONENT_PX).sum())
    return (("ink_components", float(components)), ("ink_share", float(ink.mean() / 255)))

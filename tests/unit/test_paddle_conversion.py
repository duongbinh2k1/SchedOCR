"""Output conversion of the Paddle adapters (no Paddle needed)."""

from __future__ import annotations

from schedocr.models.paddle.adapters import _box, polygon


def test_region_boxes_are_truncated_as_paddlex_crops_them() -> None:
    assert _box([774.2, 237.7, 1379.1, 677.9]) == (774, 237, 1379, 677)


def test_polygons_accept_boxes_points_and_flat_coordinates() -> None:
    square = ((1, 2), (5, 2), (5, 6), (1, 6))
    assert polygon([1, 2, 5, 6]) == square
    assert polygon([[1, 2], [5, 2], [5, 6], [1, 6]]) == square

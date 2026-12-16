from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pymupdf
import pytest

from schedocr.core.ids import JobId, PageId
from schedocr.core.jobs import Page
from schedocr.node.render import PageImages, PageRef, describe, render


def test_an_image_is_described_from_its_header_and_rendered_as_bgr(tmp_path: Path) -> None:
    image = np.zeros((30, 50, 3), dtype=np.uint8)
    image[:, :, 2] = 255  # red, in BGR
    cv2.imwrite(str(tmp_path / "a.png"), image)
    [info] = describe(tmp_path / "a.png")
    assert (info.width, info.height) == (50, 30)
    out = render(info.ref)
    assert out.shape == (30, 50, 3) and out.dtype == np.uint8 and out[0, 0].tolist() == [0, 0, 255]


def test_pdf_pages_have_the_size_they_render_at(tmp_path: Path) -> None:
    doc = pymupdf.open()
    for w, h in [(595.3, 841.9), (300.7, 200.3)]:
        doc.new_page(width=w, height=h)
    doc.save(tmp_path / "d.pdf")
    infos = describe(tmp_path / "d.pdf")
    assert [i.ref for i in infos] == [
        PageRef(tmp_path / "d.pdf", 0),
        PageRef(tmp_path / "d.pdf", 1),
    ]
    for info in infos:
        assert render(info.ref).shape == (info.height, info.width, 3)
    with pytest.raises(ValueError, match="not a PDF"):
        describe(tmp_path / "x.txt")


def test_page_images_are_read_once_and_checked_against_the_page() -> None:
    reads: list[str] = []

    def read(page: Page) -> np.ndarray:
        reads.append(page.page_id)
        return np.zeros((10, 20, 3), dtype=np.uint8)

    images = PageImages(read)
    good = Page(PageId("p"), JobId("j"), 0, 20, 10)
    images.prefetch(good)
    assert images.get(good).shape == (10, 20, 3) and images.get(good) is images.get(good)
    assert reads == ["p"]
    with pytest.raises(ValueError, match="the page says"):
        images.get(Page(PageId("q"), JobId("j"), 0, 99, 10))
    images.release(PageId("p"))
    images.get(good)
    assert reads == ["p", "q", "p"]
    images.close()

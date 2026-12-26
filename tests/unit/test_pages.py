from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pymupdf
import pytest

from schedocr.core.ids import JobId, PageId
from schedocr.core.jobs import Page
from schedocr.node.images import PageImages
from schedocr.pages import PageRef, describe, render, view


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


def test_pages_are_read_ahead_only_up_to_the_limit_and_a_needed_page_does_not_wait() -> None:
    import threading

    reads: list[str] = []
    lock = threading.Lock()
    slow = threading.Event()

    def read(page: Page) -> np.ndarray:
        if page.page_id == "p0":
            assert slow.wait(10)  # the read-ahead is stuck on p0
        with lock:
            reads.append(page.page_id)
        return np.zeros((10, 20, 3), dtype=np.uint8)

    images = PageImages(read, threads=1, read_ahead=2)
    pages = [Page(PageId(f"p{i}"), JobId("j"), i, 20, 10) for i in range(5)]
    for page in pages:
        images.prefetch(page)
    images.get(pages[4])  # needed now: decoded while the read-ahead waits
    images.get(pages[1])  # read ahead, not started: moved to the threads for pages needed now
    assert reads == ["p4", "p1"]  # the read-ahead itself is still stuck on p0
    slow.set()
    for page in pages[:4]:
        images.get(page)
    images.close()
    assert sorted(reads) == ["p0", "p1", "p2", "p3", "p4"]  # each read once


def test_a_page_whose_decoding_hangs_fails_instead_of_holding_up_the_node(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import threading
    import time

    from schedocr.node import images as module

    monkeypatch.setattr(module, "READ_TIMEOUT_S", 0.2)
    stuck = threading.Event()

    def read(page: Page) -> np.ndarray:
        stuck.wait(10)
        return np.zeros((page.height, page.width, 3), np.uint8)

    images = PageImages(read)
    page = Page(PageId("j-p0"), JobId("j"), 0, 20, 10)
    started = time.monotonic()
    with pytest.raises(TimeoutError):
        images.get(page)
    images.close()  # not waiting for the decode either
    assert time.monotonic() - started < 2
    stuck.set()


def test_a_hung_decode_does_not_keep_the_process_from_exiting() -> None:
    import subprocess
    import sys
    import time

    code = (
        "import threading, numpy as np\n"
        "from schedocr.core.ids import JobId, PageId\n"
        "from schedocr.core.jobs import Page\n"
        "from schedocr.node.images import PageImages\n"
        "started = threading.Event()\n"
        "def read(page):\n"
        "    started.set()\n"
        "    threading.Event().wait()\n"
        "images = PageImages(read)\n"
        "images.prefetch(Page(PageId('j-p0'), JobId('j'), 0, 20, 10))\n"
        "assert started.wait(10)  # the decode is under way, not just queued\n"
        "images.close()\n"
    )
    started = time.monotonic()
    done = subprocess.run([sys.executable, "-c", code], timeout=60, check=False)
    assert done.returncode == 0 and time.monotonic() - started < 30


def test_a_page_is_shown_no_larger_than_asked_and_never_enlarged(tmp_path: Path) -> None:
    def shown(width: int, height: int, max_px: int) -> tuple[int, int]:
        path = tmp_path / f"{width}x{height}.png"
        cv2.imwrite(str(path), np.full((height, width, 3), 255, np.uint8))
        data = np.frombuffer(view(PageRef(path), max_px), np.uint8)
        image = cv2.imdecode(data, cv2.IMREAD_COLOR)
        assert image is not None
        return int(image.shape[0]), int(image.shape[1])

    assert shown(300, 150, 100) == (50, 100)
    assert shown(3000, 2, 100) == (1, 100)
    assert shown(30, 20, 100) == (20, 30)


def test_a_page_that_cannot_be_read_is_named_without_its_folder(tmp_path: Path) -> None:
    """The message reaches the client that sent the file."""
    (tmp_path / "bad.png").write_bytes(b"not a PNG")
    with pytest.raises(ValueError, match=r"^cannot read bad\.png$"):
        render(PageRef(tmp_path / "bad.png"))

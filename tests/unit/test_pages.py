from __future__ import annotations

import struct
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

import cv2
import numpy as np
import pymupdf
import pytest
from PIL import Image as PILImage

from schedocr import timeouts
from schedocr.core.ids import JobId, PageId
from schedocr.core.jobs import Page
from schedocr.node.images import PageImages
from schedocr.pages import PDF_PROCESSES, PageReader, PageRef, describe, render, view
from schedocr.processes import ProcessDiedError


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


def a_pdf(path: Path, pages: int = 1) -> Path:
    doc = pymupdf.open()
    for _ in range(pages):
        doc.new_page(width=100, height=50)
    doc.save(path)
    return path


def test_a_node_reads_pdfs_in_other_processes_and_images_in_its_own(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cv2.imwrite(str(tmp_path / "i.png"), np.full((20, 30, 3), 7, np.uint8))
    (tmp_path / "broken.pdf").write_bytes(b"%PDF-1.7 and no more")
    pdf = a_pdf(tmp_path / "d.pdf", pages=2)
    with closing(PageReader()) as reader:
        [info] = reader.describe(tmp_path / "i.png")
        assert reader.render(info.ref).shape == (20, 30, 3)
        assert reader._sizes.children() == reader._pages.children() == []  # none without a PDF
        assert reader.describe(pdf) == describe(pdf)  # read here, so in any case
        assert np.array_equal(reader.render(PageRef(pdf, 1)), render(PageRef(pdf, 1)))
        with pytest.raises(ValueError, match="broken"):
            reader.describe(tmp_path / "broken.pdf")
        # from here on this process can read no PDF
        monkeypatch.setitem(sys.modules, "pymupdf", None)
        with pytest.raises(ImportError):
            describe(pdf)
        assert len(reader.describe(pdf)) == 2 and reader.render(PageRef(pdf)).shape == (100, 200, 3)


def test_a_page_that_takes_too_long_to_draw_fails_and_nothing_stands_still_meanwhile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    crowded = pymupdf.open()
    page = crowded.new_page(width=600, height=800)
    page.insert_text((10, 10), "x")
    lines = (b"%d 0 m %d 800 l S\n" % (i % 600, i * 7 % 600) for i in range(30_000))
    crowded.update_stream(page.get_contents()[0], b"".join(lines))  # some 20 s to draw
    crowded.save(tmp_path / "crowded.pdf")
    monkeypatch.setattr(timeouts, "DRAW_S", 3)
    with closing(PageReader()) as reader, ThreadPoolExecutor(PDF_PROCESSES) as others:
        assert len(reader.describe(tmp_path / "crowded.pdf")) == 1
        ref = PageRef(tmp_path / "crowded.pdf")
        drawn, _ = [others.submit(reader.render, ref) for _ in range(PDF_PROCESSES)]
        # nor does an upload wait for pages that hang
        assert len(reader.describe(a_pdf(tmp_path / "d.pdf"))) == 1 and not drawn.done()
        still_s, last = 0.0, time.monotonic()
        while not drawn.done():
            time.sleep(0.01)
            still_s, last = max(still_s, time.monotonic() - last), time.monotonic()
        assert still_s < 1
        with pytest.raises(ProcessDiedError, match=r"crowded\.pdf: its PDF page process died"):
            drawn.result()
        assert reader.render(PageRef(tmp_path / "d.pdf")).shape == (100, 200, 3)  # the next one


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

    monkeypatch.setattr(timeouts, "PAGE_READ_S", 0.2)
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


def tiff(path: Path, *more: dict[int, int], end: int = 0) -> Path:
    """A 50 x 30 page, then a directory with each of ``more`` (tag -> value), whose images
    nobody could decode; the last one points to ``end`` as the next."""
    PILImage.new("RGB", (50, 30)).save(path)
    data = bytearray(path.read_bytes())
    [at] = struct.unpack_from("<I", data, 4)
    for tags in more:
        link = at + 2 + 12 * struct.unpack_from("<H", data, at)[0]
        at = len(data)
        struct.pack_into("<I", data, link, at)
        data += struct.pack("<H", len(tags))
        for tag, value in sorted(tags.items()):
            data += struct.pack("<HHII", tag, 4, 1, value)
        data += bytes(4)
    end = struct.unpack_from("<I", data, 4)[0] if end == FIRST else end
    struct.pack_into("<I", data, at + 2 + 12 * struct.unpack_from("<H", data, at)[0], end)
    path.write_bytes(data)
    return path


SIZE = {256: 50, 257: 30}
FIRST = -1  # ``end``: the first directory


@pytest.mark.parametrize(
    "more",
    [
        [SIZE],
        [{**SIZE, 254: 2}],  # said to be a page
        [{**SIZE, 259: 34712}],  # in a compression PIL does not know
        [{**SIZE, 254: 1}, SIZE],  # after a smaller copy of the first
    ],
)
def test_a_tiff_of_several_pages_is_refused_not_cut_to_its_first(
    tmp_path: Path, more: list[dict[int, int]]
) -> None:
    with pytest.raises(ValueError, match="a TIFF of several pages"):
        describe(tiff(tmp_path / "a.tif", *more))


@pytest.mark.parametrize(
    ("more", "end"),
    [
        ([], 0),
        ([{**SIZE, 254: 1, 259: 34712}], 0),  # a smaller copy, however it is packed
        ([{**SIZE, 254: 4}, {**SIZE, 254: 5}], 0),  # masks
        ([{**SIZE, 255: 2}], 0),  # a smaller copy, by the tag of old
        ([], 10**6),  # the next page would be past the end of the file
        ([], 9),  # or in the middle of something else
        ([], FIRST),  # or the first again
        ([{**SIZE, 254: 1}], FIRST),
    ],
)
def test_a_tiff_of_one_page_is_read_whatever_comes_with_it(
    tmp_path: Path, more: list[dict[int, int]], end: int
) -> None:
    [info] = describe(tiff(tmp_path / "a.tif", *more, end=end))
    assert (info.width, info.height) == (50, 30)
    assert render(info.ref).shape == (30, 50, 3)


def test_a_tiff_written_by_pil_and_a_long_one_are_told_quickly(tmp_path: Path) -> None:
    first, second = PILImage.new("RGB", (50, 30)), PILImage.new("RGB", (40, 30))
    for big in (False, True):
        path = tmp_path / f"{big}.tif"
        first.save(path, save_all=True, append_images=[second], big_tiff=big)
        with pytest.raises(ValueError, match="a TIFF of several pages"):
            describe(path)
        first.save(path, big_tiff=big)
        assert len(describe(path)) == 1
    with pytest.raises(ValueError, match="a TIFF of several pages"):
        describe(tiff(tmp_path / "copies.tif", *[{**SIZE, 254: 1}] * 101))

"""Page images: documents (PDF or image files) to BGR page images, read ahead off the loop.

Intake describes a document's pages from its header alone (sizes, without decoding), so a
job can be planned as soon as it arrives. Decoding happens in a small thread pool: pages are
read ahead in arrival order, at most ``READ_AHEAD`` of them not yet asked for, and a page a
worker needs that is not decoding yet is decoded in threads of its own, not queued behind
the read-ahead; the loop only waits if it is not decoded yet. Images are
released when their page is done, so memory follows the pages in flight, not the backlog.
"""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from schedocr.core.contracts import Image
from schedocr.core.ids import PageId
from schedocr.core.jobs import Page

IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"})
PDF_DPI = 144  # PaddleX renders PDF pages at 144 DPI
READ_THREADS = 4
READ_AHEAD = 16  # pages decoded before a worker needs them


@dataclass(frozen=True, slots=True)
class PageRef:
    """Where a page comes from: an image file, or page ``index`` of a PDF."""

    path: Path
    index: int = 0


@dataclass(frozen=True, slots=True)
class PageInfo:
    ref: PageRef
    width: int
    height: int


def describe(path: Path, dpi: int = PDF_DPI) -> list[PageInfo]:
    """The pages of a document and their pixel sizes, read from the header only."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        import pymupdf

        with pymupdf.open(path) as doc:
            zoom = pymupdf.Matrix(dpi / 72, dpi / 72)
            # the integer rectangle a pixmap at this zoom covers, exactly as rendering rounds
            rects = [(p.rect * zoom).irect for p in doc]
            return [PageInfo(PageRef(path, i), r.width, r.height) for i, r in enumerate(rects)]
    if suffix in IMAGE_SUFFIXES:
        from PIL import Image as PILImage

        with PILImage.open(path) as im:
            width, height = im.size
        return [PageInfo(PageRef(path), width, height)]
    raise ValueError(f"{path}: not a PDF or an image")


def render(ref: PageRef, dpi: int = PDF_DPI) -> Image:
    """The page as a BGR uint8 image."""
    if ref.path.suffix.lower() == ".pdf":
        import pymupdf

        with pymupdf.open(ref.path) as doc:
            pix = doc[ref.index].get_pixmap(dpi=dpi, alpha=False)
            rgb = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)
            return np.ascontiguousarray(rgb[:, :, ::-1])
    # orientation as stored, as the header sizes are read: EXIF rotation is not applied
    image = cv2.imread(str(ref.path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise ValueError(f"cannot read {ref.path}")
    return np.asarray(image, dtype=np.uint8)


class PageImages:
    """Page images of the pages in flight, decoded ahead in threads."""

    def __init__(
        self,
        read: Callable[[Page], Image],
        threads: int = READ_THREADS,
        read_ahead: int = READ_AHEAD,
    ) -> None:
        self._read = read
        self._pool = ThreadPoolExecutor(threads, thread_name_prefix="schedocr-render")
        # pages needed now: not behind the read-ahead
        self._now = ThreadPoolExecutor(threads, thread_name_prefix="schedocr-render-now")
        self._read_ahead = read_ahead
        self._images: dict[PageId, Future[Image]] = {}
        self._ahead: set[PageId] = set()  # decoded (or decoding) but not asked for yet
        self._waiting: dict[PageId, Page] = {}  # to read ahead, in arrival order

    def prefetch(self, page: Page) -> None:
        if page.page_id not in self._images and page.page_id not in self._waiting:
            self._waiting[page.page_id] = page
            self._fill()

    def get(self, page: Page) -> Image:
        future = self._images.get(page.page_id)
        if future is None or future.cancel():  # not started yet: decode it now
            self._waiting.pop(page.page_id, None)
            self._images[page.page_id] = self._now.submit(self._checked, page)
        self._ahead.discard(page.page_id)
        self._fill()
        return self._images[page.page_id].result()

    def release(self, page_id: PageId) -> None:
        self._waiting.pop(page_id, None)
        self._ahead.discard(page_id)
        future = self._images.pop(page_id, None)
        if future is not None:
            future.cancel()
        self._fill()

    def close(self) -> None:
        self._pool.shutdown(cancel_futures=True)
        self._now.shutdown(cancel_futures=True)

    def _fill(self) -> None:
        while self._waiting and len(self._ahead) < self._read_ahead:
            page_id = next(iter(self._waiting))
            self._images[page_id] = self._pool.submit(self._checked, self._waiting.pop(page_id))
            self._ahead.add(page_id)

    def _checked(self, page: Page) -> Image:
        image = self._read(page)
        if image.shape[:2] != (page.height, page.width):
            raise ValueError(
                f"{page.page_id}: image is {image.shape[1]}x{image.shape[0]}, "
                f"the page says {page.width}x{page.height}"
            )
        return image

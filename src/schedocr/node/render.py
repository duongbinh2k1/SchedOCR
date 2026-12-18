"""Page images: documents (PDF or image files) to BGR page images, read ahead off the loop.

Intake describes a document's pages from its header alone (sizes, without decoding), so a
job can be planned as soon as it arrives. Decoding happens in a small thread pool, started
when the job is submitted; the loop only waits if a worker needs a page that is not decoded
yet. Images are released when their page is done, so memory follows the pages in flight.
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

    def __init__(self, read: Callable[[Page], Image], threads: int = READ_THREADS) -> None:
        self._read = read
        self._pool = ThreadPoolExecutor(threads, thread_name_prefix="schedocr-render")
        self._images: dict[PageId, Future[Image]] = {}

    def prefetch(self, page: Page) -> None:
        if page.page_id not in self._images:
            self._images[page.page_id] = self._pool.submit(self._checked, page)

    def get(self, page: Page) -> Image:
        self.prefetch(page)
        return self._images[page.page_id].result()

    def release(self, page_id: PageId) -> None:
        future = self._images.pop(page_id, None)
        if future is not None:
            future.cancel()

    def close(self) -> None:
        self._pool.shutdown(cancel_futures=True)

    def _checked(self, page: Page) -> Image:
        image = self._read(page)
        if image.shape[:2] != (page.height, page.width):
            raise ValueError(
                f"{page.page_id}: image is {image.shape[1]}x{image.shape[0]}, "
                f"the page says {page.width}x{page.height}"
            )
        return image

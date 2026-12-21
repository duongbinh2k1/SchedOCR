"""Documents (PDF or image files) to BGR page images: sizes from the header alone
(``describe``), so a job can be planned before any page is decoded, and decoding (``render``).
Used by the server's intake, the node's page images and the profiling tool alike, so every
one of them sees the same pixels."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from schedocr.core.contracts import Image

IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"})
PDF_DPI = 144  # PaddleX renders PDF pages at 144 DPI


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

        # only the header is read here; the size limit is the caller's (the server's
        # MAX_PAGE_PIXELS), not PIL's guess (a warning from 89 M pixels, an error from 179 M).
        # PIL has no per-call limit, so this is process-wide: the server's process opens no
        # other image with PIL (pages are decoded by OpenCV, render below; assembly runs in
        # processes of its own), and `parse` and profiling read the user's own files
        PILImage.MAX_IMAGE_PIXELS = None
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

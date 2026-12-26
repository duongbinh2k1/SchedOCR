"""Documents (PDF or image files) to BGR page images: sizes from the header alone
(``describe``), so a job can be planned before any page is decoded, and decoding (``render``).
Used by the server's intake, the node's page images (both by way of ``PageReader``) and the
profiling tool alike, so every one of them sees the same pixels."""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import dataclass
from pathlib import Path
from typing import TypeVar

import cv2
import numpy as np

from schedocr import timeouts
from schedocr.core.contracts import Image
from schedocr.processes import ProcessDiedError, Processes

IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"})
MAX_NAME_BYTES = 255  # of a file, on the usual file systems
PDF_DPI = 144  # PaddleX renders PDF pages at 144 DPI
TIFF_WIDTH, TIFF_HEIGHT = 256, 257  # tags
TIFF_SUBFILE, TIFF_OLD_SUBFILE = 254, 255  # tags: what an image of the file is
TIFF_PARTS = frozenset({1, 3, 4, 5, 6, 7})  # with bit 0, a reduced copy; with bit 2, a mask
TIFF_OLD_REDUCED = 2
TIFF_MAX_DIRECTORIES = 100
VIEW_PX = 1800  # the longest side of a page shown to a person
VIEW_QUALITY = 85
PDF_PROCESSES = 2  # that draw the pages of a PageReader

T = TypeVar("T")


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
    if _is_pdf(path):
        import pymupdf

        with pymupdf.open(path) as doc:
            zoom = pymupdf.Matrix(dpi / 72, dpi / 72)
            # the integer rectangle a pixmap at this zoom covers, exactly as rendering rounds
            rects = [(p.rect * zoom).irect for p in doc]
            return [PageInfo(PageRef(path, i), r.width, r.height) for i, r in enumerate(rects)]
    if path.suffix.lower() in IMAGE_SUFFIXES:
        from PIL import Image as PILImage

        # only the header is read here; the size limit is the caller's (the server's
        # MAX_PAGE_PIXELS), not PIL's guess (a warning from 89 M pixels, an error from 179 M).
        # PIL has no per-call limit, so this is process-wide: the server's process opens no
        # other image with PIL (pages are decoded by OpenCV, render below; assembly runs in
        # processes of its own), and `parse` and profiling read the user's own files
        PILImage.MAX_IMAGE_PIXELS = None
        with PILImage.open(path) as im:
            width, height = im.size
            if im.format == "TIFF" and _more_pages(path):
                # only the first would be read, and the others lost without a word
                raise ValueError("a TIFF of several pages: send it as a PDF, or page by page")
        return [PageInfo(PageRef(path), width, height)]
    raise ValueError(f"{path}: not a PDF or an image")


def _is_pdf(path: Path) -> bool:
    return path.suffix.lower() == ".pdf"


def _more_pages(path: Path) -> bool:
    """Whether a TIFF holds a page after its first. Only the tags of its directories are read,
    so an image PIL cannot decode still counts; a smaller copy of a page or its transparency
    mask is no page, and a directory that cannot be read ends the file, as for OpenCV."""
    from PIL.TiffImagePlugin import ImageFileDirectory_v2

    with path.open("rb") as f:
        header = f.read(8)
        if 43 in header[2:4]:  # BigTIFF: a longer header
            header += f.read(8)
        directory = ImageFileDirectory_v2(header)
        seen = {0}
        for n in range(TIFF_MAX_DIRECTORIES):
            if directory.next in seen:  # the end, or back at an earlier one
                return False
            seen.add(directory.next)
            f.seek(directory.next)
            directory.load(f)
            if not (directory.get(TIFF_WIDTH) and directory.get(TIFF_HEIGHT)):
                return False
            part = directory.get(TIFF_SUBFILE, 0) in TIFF_PARTS
            if n and not part and directory.get(TIFF_OLD_SUBFILE) != TIFF_OLD_REDUCED:
                return True
    return True  # no page has that many copies


def render(ref: PageRef, dpi: int = PDF_DPI) -> Image:
    """The page as a BGR uint8 image."""
    if _is_pdf(ref.path):
        import pymupdf

        with pymupdf.open(ref.path) as doc:
            pix = doc[ref.index].get_pixmap(dpi=dpi, alpha=False)
            rgb = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)
            return np.ascontiguousarray(rgb[:, :, ::-1])
    # orientation as stored, as the header sizes are read: EXIF rotation is not applied
    image = cv2.imread(str(ref.path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise ValueError(f"cannot read {ref.path.name}")  # clients are told
    return np.asarray(image, dtype=np.uint8)


def view(ref: PageRef, max_px: int = VIEW_PX) -> bytes:
    """The page as a JPEG to look at, its longest side at most ``max_px``."""
    image = render(ref)
    scale = max_px / max(image.shape[:2])
    if scale < 1:
        height, width = (max(1, round(side * scale)) for side in image.shape[:2])
        image = np.asarray(
            cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA), dtype=np.uint8
        )
    ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, VIEW_QUALITY])
    if not ok:
        raise ValueError(f"cannot encode {ref.path}")
    return data.tobytes()


class PageReader:
    """``describe`` and ``render`` for a process that has more to do than that. PDFs are read
    in processes of their own: MuPDF holds Python's global lock while it works, about 0.1 s for
    a scanned page and up to a minute for one with tens of thousands of lines, and all else in
    the process would stand still; a damaged file may crash it, or keep it forever. An image is
    read in the caller's thread: OpenCV lets go of the lock."""

    def __init__(self) -> None:
        # each started when first needed; no call is tried again: others may be waiting. Sizes
        # apart, so that uploads and the pages of accepted jobs do not wait for each other
        self._sizes = Processes("PDF size", 1, timeout_s=timeouts.DRAW_S)
        self._pages = Processes("PDF page", PDF_PROCESSES, timeout_s=timeouts.DRAW_S)

    def describe(self, path: Path) -> list[PageInfo]:
        if not _is_pdf(path):
            return describe(path)
        return _in(self._sizes, path, describe, path)

    def render(self, ref: PageRef) -> Image:
        if not _is_pdf(ref.path):
            return render(ref)
        return _in(self._pages, ref.path, render, ref)

    def close(self) -> None:
        self._sizes.close()
        self._pages.close()


def _in(processes: Processes, path: Path, read: Callable[..., T], *args: object) -> T:
    future: Future[T] = processes.submit(_plain_errors, read, *args)
    try:
        return future.result()
    except ProcessDiedError as e:
        raise ProcessDiedError(f"{path.name}: {e}") from None


def _plain_errors(read: Callable[..., T], *args: object) -> T:
    """MuPDF's own exceptions may not survive the way from one process to another."""
    try:
        return read(*args)
    except Exception as e:
        raise ValueError(str(e) or repr(e)) from None

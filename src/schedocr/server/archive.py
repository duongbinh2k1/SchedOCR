"""A done job as one ZIP file: its pages in one Markdown file, and the figures it links to."""

from __future__ import annotations

import tempfile
import zipfile
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import IO

from schedocr.node.output import relink
from schedocr.workflow.base import figure_link

IN_MEMORY_BYTES = 32 << 20  # a larger archive goes to a temporary file


def write_archive(
    name: str,
    pages: Iterable[tuple[int, str]],
    figures: Callable[[int], Mapping[str, Path]],
) -> IO[bytes]:
    """``name``.md and ``imgs/``, zipped, ready to be read. ``pages``: the index and Markdown
    of each; ``figures``: the files of a page's figures, by name (one that is gone is left
    out)."""
    out: IO[bytes] = tempfile.SpooledTemporaryFile(IN_MEMORY_BYTES)  # noqa: SIM115
    texts = []
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as archive:
        for index, markdown in pages:
            files = figures(index)
            for figure, path in files.items():
                try:
                    archive.write(path, figure_link(figure, index), zipfile.ZIP_STORED)
                except FileNotFoundError:
                    continue
            texts.append(relink(markdown, index, files))
        archive.writestr(f"{name}.md", "\n\n".join(texts) + "\n")
    out.seek(0)
    return out

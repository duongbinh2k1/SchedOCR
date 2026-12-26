"""A done job as one ZIP file: its pages in one Markdown file, and the figures it links to."""

from __future__ import annotations

import tempfile
import zipfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import IO, Any

from schedocr.node.output import figure_file, relink

IN_MEMORY_BYTES = 32 << 20  # a larger archive goes to a temporary file


def write_archive(
    name: str, pages: Sequence[Mapping[str, Any]], figures: Callable[[int], Mapping[str, Path]]
) -> IO[bytes]:
    """``name``.md and ``imgs/``, zipped, ready to be read. ``pages``: as in a job's result;
    ``figures``: the files of a page's figures, by name (one that is gone is left out)."""
    out: IO[bytes] = tempfile.SpooledTemporaryFile(IN_MEMORY_BYTES)  # noqa: SIM115
    texts = []
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as archive:
        for page in pages:
            index = page["index"]
            files = figures(index)
            for figure, path in files.items():
                try:
                    archive.write(path, figure_file(index, figure), zipfile.ZIP_STORED)
                except FileNotFoundError:
                    continue
            texts.append(relink(page["markdown"], index, [f"imgs/{f}" for f in files]))
        archive.writestr(f"{name}.md", "\n\n".join(texts) + "\n")
    out.seek(0)
    return out

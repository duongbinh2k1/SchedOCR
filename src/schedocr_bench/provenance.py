"""What produced a result: commit, command line and package versions (04-experiments §4.1)."""

from __future__ import annotations

import subprocess
import sys
from importlib import metadata
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent

# scripts/ is left out: what they ask for is in the command line
CODE = (":/src", ":/configs", ":/pyproject.toml")
# recorded, but not compared by ``attempt``
PACKAGES = ("paddlepaddle-gpu", "paddleocr", "paddlex", "numpy")


def versions() -> dict[str, str | None]:
    """The versions of PACKAGES and of the ``cv2`` in use, None if not installed. Two packages
    provide ``cv2``, ours and PaddleX's, so the module itself is asked."""

    def version(name: str) -> str | None:
        try:
            return metadata.version(name)
        except metadata.PackageNotFoundError:
            return None

    found = {name: version(name) for name in PACKAGES}
    try:
        import cv2
    except ImportError:
        return {**found, "cv2": None}
    return {**found, "cv2": cv2.__version__}


def _git(*args: str) -> str | None:
    done = subprocess.run(
        ["git", "-C", str(HERE), *args], capture_output=True, text=True, check=False
    )
    return done.stdout.strip() if done.returncode == 0 else None


def same_code(commit: str, other: str = "HEAD") -> bool:
    """Whether two commits have the same code; False if git does not know one of them."""
    return commit == other or _git("diff", "--quiet", commit, other, "--", *CODE) is not None


def provenance() -> dict[str, Any]:
    commit = _git("rev-parse", "HEAD")
    return {
        "commit": commit,
        # new files count too
        "dirty": bool(_git("status", "--porcelain", "--", *CODE)) if commit else None,
        "argv": sys.argv,
        "packages": versions(),
    }

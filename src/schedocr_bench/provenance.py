"""What produced a result: the code's commit, the command line and the versions of the
packages the models run on (04-experiments §4.1)."""

from __future__ import annotations

import subprocess
import sys
from importlib import metadata
from pathlib import Path
from typing import Any

# git finds the repository from any directory inside it
HERE = Path(__file__).resolve().parent

# what a run is made of, from the repository root. Not scripts/: what they ask for is in a
# run's command line
CODE = (":/src", ":/configs", ":/pyproject.toml")
# installed apart from the code (`make setup-paddle`): recorded, not compared by ``attempt``
PACKAGES = ("paddlepaddle-gpu", "paddleocr", "paddlex", "numpy")


def versions() -> dict[str, str | None]:
    """Each of PACKAGES's installed version, and that of the ``cv2`` in use (None: not
    installed). Two packages provide ``cv2``, ours and PaddleX's: the one installed last is
    used, so the module is asked, not the packages."""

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
    """What git prints; None if it fails."""
    done = subprocess.run(
        ["git", "-C", str(HERE), *args], capture_output=True, text=True, check=False
    )
    return done.stdout.strip() if done.returncode == 0 else None


def same_code(commit: str, other: str = "HEAD") -> bool:
    """Whether two commits (``HEAD``: the one checked out now) have the same code; not if git
    does not know one of them."""
    return commit == other or _git("diff", "--quiet", commit, other, "--", *CODE) is not None


def provenance() -> dict[str, Any]:
    commit = _git("rev-parse", "HEAD")
    return {
        "commit": commit,
        # the code differs from the commit (new files count too; docs do not):
        "dirty": bool(_git("status", "--porcelain", "--", *CODE)) if commit else None,
        "argv": sys.argv,
        "packages": versions(),
    }

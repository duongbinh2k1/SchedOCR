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


# what a run is made of, from the repository root (docs, tests and deploy/ are not); also
# scripts/lib.sh's list (it reads this line)
CODE = (":/src", ":/configs", ":/scripts", ":/pyproject.toml")
# installed apart from the code (`make setup-paddle`): recorded, not compared by the scripts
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


def provenance() -> dict[str, Any]:
    def git(*args: str) -> str:
        done = subprocess.run(
            ["git", "-C", str(HERE), *args], capture_output=True, text=True, check=False
        )
        return done.stdout.strip() if done.returncode == 0 else ""

    commit = git("rev-parse", "HEAD") or None
    return {
        "commit": commit,
        # the code differs from the commit (new files count too; docs do not):
        "dirty": bool(git("status", "--porcelain", "--", *CODE)) if commit else None,
        "argv": sys.argv,
        "packages": versions(),
    }

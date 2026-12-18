"""What produced a result: the code's commit and the command line (04-experiments §4.1)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

# git finds the repository from any directory inside it
HERE = Path(__file__).resolve().parent


def provenance() -> dict[str, Any]:
    def git(*args: str) -> str:
        done = subprocess.run(
            ["git", "-C", str(HERE), *args], capture_output=True, text=True, check=False
        )
        return done.stdout.strip() if done.returncode == 0 else ""

    commit = git("rev-parse", "HEAD") or None
    return {
        "commit": commit,
        # new files not yet committed count too: they may be code the run used
        "dirty": bool(git("status", "--porcelain")) if commit else None,  # None: no git
        "argv": sys.argv,
    }

"""Default locations, relative to the directory a command runs in (the repository root)."""

from __future__ import annotations

from pathlib import Path

CATALOG = Path("configs/models.yaml")
PROFILE = Path("configs/profiles/rtx5060ti_20261219.yaml")
MODEL_DIR = Path("models")  # downloaded model weights

"""The built-in plugins. Importing a plugin module registers it; it must load its framework
only when used. Entry points call :func:`load_plugins` before they resolve a catalog."""

from __future__ import annotations

import importlib
from collections.abc import Iterable

BUILTIN = (
    "schedocr.workflow.ppstructure.workflow",
    "schedocr.runtime.paddle",
    "schedocr.models.paddle.adapters",
)


def load_plugins(more: Iterable[str] = ()) -> None:
    """Import the built-in plugins and ``more`` modules."""
    for module in (*BUILTIN, *more):
        importlib.import_module(module)

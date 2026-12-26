"""The built-in plugins. Importing a plugin module registers it (``@adapters.register``,
``@workflows.register``, ``@runtimes.register``); entry points call :func:`load_plugins`
once, so the registries are complete before a catalog is resolved. None of these imports
loads a framework: adapters and runtimes import theirs only when used."""

from __future__ import annotations

import importlib
from collections.abc import Iterable

BUILTIN = (
    "schedocr.workflow.ppstructure.workflow",
    "schedocr.runtime.paddle",
    "schedocr.models.paddle.adapters",
)


def load_plugins(more: Iterable[str] = ()) -> None:
    """The built-in ones, and ``more`` modules (another runtime, adapters or workflow)."""
    for module in (*BUILTIN, *more):
        importlib.import_module(module)

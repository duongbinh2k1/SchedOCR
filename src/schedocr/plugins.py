"""The built-in plugins. Importing a plugin module registers it (``@adapters.register``,
``@workflows.register``, ``@runtimes.register``); entry points call :func:`load_builtin`
once, so the registries are complete before a catalog is resolved. None of these imports
loads a framework: adapters and runtimes import theirs only when used."""

from __future__ import annotations

import importlib

BUILTIN = (
    "schedocr.workflow.ppstructure.workflow",
    "schedocr.runtime.paddle",
    "schedocr.models.paddle.adapters",
)


def load_builtin() -> None:
    for module in BUILTIN:
        importlib.import_module(module)

"""Errors shared across packages."""

from __future__ import annotations


class OutOfMemory(Exception):  # noqa: N818 - reads as a condition, like MemoryError
    """A runtime could not allocate within the worker's budget; the model is still usable."""


class ConfigError(ValueError):
    """A configuration, a profile or a worker budget is invalid."""


class DuplicateJobError(ValueError):
    """A job id was submitted twice."""

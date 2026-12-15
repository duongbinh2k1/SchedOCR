"""Typed identifiers: plain strings or ints at runtime, distinct types for the checker."""

from __future__ import annotations

from typing import NewType

JobId = NewType("JobId", str)
PageId = NewType("PageId", str)
TaskId = NewType("TaskId", int)
WorkerId = NewType("WorkerId", str)

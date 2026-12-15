"""Task kinds and model keys."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class TaskKind(StrEnum):
    """A unit of work the planner batches; each kind has one input/output contract."""

    LAYOUT = "layout"
    TEXT_DET = "text_det"
    TEXT_REC = "text_rec"
    TABLE = "table"
    FORMULA = "formula"


# Kinds every page runs first; nothing else on a page can start before them.
HEAD_KINDS = frozenset({TaskKind.LAYOUT, TaskKind.TEXT_DET})


@dataclass(frozen=True, slots=True, order=True)
class ModelKey:
    """A model as the planner knows it: its kind and its name in the model catalog."""

    kind: TaskKind
    name: str

    def __str__(self) -> str:
        return f"{self.kind}/{self.name}"

    @classmethod
    def parse(cls, text: str) -> ModelKey:
        kind, sep, name = text.partition("/")
        if not sep or not name:
            raise ValueError(f"model key must be '<kind>/<name>': {text!r}")
        return cls(TaskKind(kind), name)

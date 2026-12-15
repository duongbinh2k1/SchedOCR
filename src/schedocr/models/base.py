"""The model adapter interface: one model behind one task kind's contract."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Protocol

from schedocr.core.contracts import TaskInput, TaskOutput
from schedocr.core.kinds import TaskKind
from schedocr.core.registry import Registry
from schedocr.core.spec import AdapterSpec
from schedocr.runtime.base import Runtime


class ModelAdapter(Protocol):
    """Built by the registry as ``factory(options)``; loaded onto a runtime later.

    ``run`` raises :class:`schedocr.core.errors.OutOfMemory` when the batch does not fit;
    the model must still work afterwards.
    """

    kind: TaskKind
    spec: AdapterSpec
    runtime: str  # the runtime's registered name

    def load(self, runtime: Runtime) -> None: ...

    def unload(self) -> None: ...

    def run(self, inputs: Sequence[TaskInput]) -> Sequence[TaskOutput]: ...


adapters: Registry[ModelAdapter] = Registry("model adapter")


def build_adapter(name: str, options: Mapping[str, Any]) -> ModelAdapter:
    return adapters.get(name)(options)

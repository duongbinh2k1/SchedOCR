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
    """Built by the registry as ``factory(options)`` from the catalog entry's options.

    - ``load`` puts the model on the runtime's device and warms it up, so the first real
      batch pays no one-off setup; ``spec`` is known from then on (it may depend on the
      model's own files). When it runs out of memory, it lets go of whatever it loaded and
      raises :class:`schedocr.core.errors.OutOfMemory`.
    - ``run`` returns one output per input, in order; it raises
      :class:`schedocr.core.errors.OutOfMemory` when the batch does not fit, and the model
      must still work afterwards.
    - ``unload`` drops every reference to device memory; the runtime's ``release`` then
      returns it to the device.
    """

    kind: TaskKind
    runtime: str  # the registered name of the runtime this adapter needs

    @property
    def spec(self) -> AdapterSpec: ...

    def load(self, runtime: Runtime) -> None: ...

    def unload(self) -> None: ...

    def run(self, inputs: Sequence[TaskInput]) -> list[TaskOutput]: ...


adapters: Registry[ModelAdapter] = Registry("model adapter")


def build_adapter(name: str, options: Mapping[str, Any]) -> ModelAdapter:
    return adapters.get(name)(options)

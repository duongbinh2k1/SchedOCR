"""The model adapter interface: one model behind one task kind's contract."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Protocol

from schedocr.config.loader import Catalog
from schedocr.core.contracts import TaskInput, TaskOutput
from schedocr.core.errors import ConfigError
from schedocr.core.kinds import TaskKind
from schedocr.core.registry import Registry
from schedocr.core.spec import AdapterSpec
from schedocr.runtime.base import Runtime, runtimes


class ModelAdapter(Protocol):
    """Built by the registry as ``factory(options)`` from the catalog entry's options."""

    kind: TaskKind
    runtime: str  # the registered name of the runtime this adapter needs

    @property
    def spec(self) -> AdapterSpec:
        """Known once the model is loaded, as it may depend on the model's files."""

    def load(self, runtime: Runtime) -> None:
        """Load and warm up; when out of memory, let go of everything and raise OutOfMemory."""

    def unload(self) -> None:
        """Drop every reference to device memory, which the runtime's ``release`` then frees."""

    def run(self, inputs: Sequence[TaskInput]) -> list[TaskOutput]:
        """One output per input, in order. After an OutOfMemory the model must still work."""


adapters: Registry[ModelAdapter] = Registry("model adapter")


def build_adapter(name: str, options: Mapping[str, Any]) -> ModelAdapter:
    return adapters.get(name)(options)


def runtime_of(catalog: Catalog) -> str:
    """The one runtime that every model in use needs. Adapters are built and checked here, as a
    worker would find a bad entry only when it loads the model, and die."""
    for key in catalog.use.values():
        entry = catalog.models[key]
        try:
            adapter = build_adapter(entry.adapter, entry.options)
        except Exception as e:
            raise ConfigError(f"{key}: adapter {entry.adapter} cannot be built: {e!r}") from e
        if (adapter.kind, adapter.runtime) != (key.kind, entry.runtime):
            raise ConfigError(
                f"{key} on runtime {entry.runtime}: adapter {entry.adapter} is for "
                f"{adapter.kind} on runtime {adapter.runtime}"
            )
    needed = {catalog.models[key].runtime for key in catalog.use.values()}
    if len(needed) != 1:
        raise ConfigError(f"the models in use need one runtime, not {sorted(needed)}")
    [runtime] = needed
    if runtime not in runtimes:
        raise ConfigError(f"unknown runtime {runtime!r} (known: {', '.join(runtimes)})")
    return runtime

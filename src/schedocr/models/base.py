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


def runtime_of(catalog: Catalog) -> str:
    """The runtime of a worker that runs this catalog's models: one for all of them. Raises
    ConfigError if there is no such runtime, or if an entry's adapter cannot be built or is
    for another kind or runtime than the entry says: a worker would otherwise find out only
    when it loads the model, and die."""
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

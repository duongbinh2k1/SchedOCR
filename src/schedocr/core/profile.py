"""Cost model: per model, memory and run time as linear functions of a batch (03-design §3.3)."""

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass

from schedocr.core.kinds import ModelKey, TaskKind
from schedocr.core.spec import AdapterSpec

Hints = tuple[tuple[str, float], ...]


def length_features(
    width: int, height: int, hints: Hints | Mapping[str, float]
) -> dict[str, float]:
    """Features of an input for output-length models: log size and log1p of each hint."""
    items = hints.items() if isinstance(hints, Mapping) else hints
    features = {"log_width": math.log(max(1, width)), "log_height": math.log(max(1, height))}
    features.update({f"log1p_{name}": math.log1p(max(0.0, value)) for name, value in items})
    return features


@dataclass(frozen=True, slots=True)
class OutputModel:
    """Output length (tokens) of one input of an autoregressive model (§3.8): log-linear in
    :func:`length_features`; a feature the input lacks counts as 0."""

    intercept: float
    coef: Mapping[str, float]

    def predict(self, width: int, height: int, hints: Hints | Mapping[str, float] = ()) -> float:
        features = length_features(width, height, hints)
        z = self.intercept + sum(c * features.get(name, 0.0) for name, c in self.coef.items())
        return math.exp(z)


@dataclass(frozen=True, slots=True)
class ModelProfile:
    model: ModelKey
    spec: AdapterSpec
    weights_bytes: int
    load_ns: int
    evict_ns: int
    act_base_bytes: int
    act_per_item_bytes: float
    act_per_px_bytes: float
    run_base_ns: int
    run_per_item_ns: float
    run_per_px_ns: float
    run_per_out_ns: float = 0.0
    output: OutputModel | None = None  # output-length model, for autoregressive models

    def __post_init__(self) -> None:
        costs = (
            self.weights_bytes,
            self.load_ns,
            self.evict_ns,
            self.act_base_bytes,
            self.act_per_item_bytes,
            self.act_per_px_bytes,
            self.run_base_ns,
            self.run_per_item_ns,
            self.run_per_px_ns,
            self.run_per_out_ns,
        )
        if min(costs) < 0:
            raise ValueError(f"{self.model}: negative cost")

    def activation_bytes(self, n: int, batch_px: int) -> int:
        """Activation memory of a batch of ``n`` inputs occupying ``batch_px`` padded pixels."""
        return self.act_base_bytes + math.ceil(
            self.act_per_item_bytes * n + self.act_per_px_bytes * batch_px
        )

    def run_ns(self, n: int, batch_px: int, max_out: int = 0) -> int:
        """Run time; ``max_out``: output tokens of the batch's longest output."""
        per_batch = (
            self.run_per_item_ns * n + self.run_per_px_ns * batch_px + self.run_per_out_ns * max_out
        )
        return self.run_base_ns + round(per_batch)


class ProfileSet:
    """Every profiled model on one GPU, plus the memory a worker holds outside its allocator."""

    __slots__ = ("_by_kind", "_profiles", "context_bytes", "gpu")

    def __init__(self, gpu: str, context_bytes: int, profiles: Iterable[ModelProfile]) -> None:
        if context_bytes < 0:
            raise ValueError("context_bytes must be >= 0")
        self.gpu = gpu
        self.context_bytes = context_bytes
        self._profiles: dict[ModelKey, ModelProfile] = {}
        for p in profiles:
            if p.model in self._profiles:
                raise ValueError(f"duplicate profile for {p.model}")
            self._profiles[p.model] = p
        self._by_kind: Mapping[TaskKind, tuple[ModelKey, ...]] = {
            k: tuple(sorted(m for m in self._profiles if m.kind is k)) for k in TaskKind
        }

    def __getitem__(self, model: ModelKey) -> ModelProfile:
        try:
            return self._profiles[model]
        except KeyError:
            raise KeyError(f"no profile for {model} on {self.gpu}") from None

    def __contains__(self, model: object) -> bool:
        return model in self._profiles

    def __iter__(self) -> Iterator[ModelProfile]:
        return iter(self._profiles.values())

    def __len__(self) -> int:
        return len(self._profiles)

    def models_for(self, kind: TaskKind) -> tuple[ModelKey, ...]:
        return self._by_kind[kind]

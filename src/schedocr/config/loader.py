"""Loading the model catalog and profiles from YAML (03-design §3.14).

Catalog (``configs/models.yaml``)::

    workflow: ppstructure-v3
    models:
      layout/pp-doclayout-plus-l: {adapter: paddle-layout, runtime: paddle, options: {...}}
    use: {layout: pp-doclayout-plus-l, ...}      # the model per kind for this run

Profile (``configs/profiles/<gpu>_<date>.yaml``)::

    gpu: RTX 5060 Ti 16GB
    context_bytes: 230000000
    source: <how it was measured>
    models:
      - model: layout/pp-doclayout-plus-l
        spec: {max_batch: 2, autoregressive: false, resize: {max_side: 1280}}
        weights_bytes: ..., load_ns: ..., evict_ns: ...
        activation: {base_bytes: ..., per_item_bytes: ..., per_px_bytes: ...}
        run: {base_ns: ..., per_item_ns: ..., per_px_ns: ..., per_out_ns: ...}
        output: {intercept: ..., coef: {log_width: ..., ...}}   # optional (decoders)
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

from schedocr.core.errors import ConfigError
from schedocr.core.kinds import ModelKey, TaskKind
from schedocr.core.profile import ModelProfile, OutputModel, ProfileSet
from schedocr.core.spec import AdapterSpec, InputResize

NO_RESIZE = InputResize()


@dataclass(frozen=True, slots=True)
class ModelEntry:
    key: ModelKey
    adapter: str
    runtime: str
    options: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class Catalog:
    workflow: str
    models: Mapping[ModelKey, ModelEntry]
    use: Mapping[TaskKind, ModelKey]  # the model each kind runs with

    def __post_init__(self) -> None:
        for kind, key in self.use.items():
            if key not in self.models or key.kind is not kind:
                raise ConfigError(f"use.{kind}: {key} is not a {kind} model in the catalog")


def load_catalog(path: Path) -> Catalog:
    raw = _read(path)
    try:
        models: dict[ModelKey, ModelEntry] = {}
        for text, entry in _mapping(raw, "models").items():
            key = ModelKey.parse(text)
            models[key] = ModelEntry(
                key, str(entry["adapter"]), str(entry["runtime"]), dict(entry.get("options", {}))
            )
        use = {
            TaskKind(kind): ModelKey(TaskKind(kind), str(name))
            for kind, name in _mapping(raw, "use").items()
        }
        return Catalog(str(raw["workflow"]), models, use)
    except (KeyError, TypeError, ValueError) as e:
        raise ConfigError(f"{path}: {e}") from e


def load_profiles(path: Path) -> ProfileSet:
    raw = _read(path)
    try:
        return ProfileSet(
            str(raw["gpu"]), int(raw["context_bytes"]), [_profile(m) for m in raw["models"]]
        )
    except (KeyError, TypeError, ValueError) as e:
        raise ConfigError(f"{path}: {e}") from e


def save_profiles(profiles: ProfileSet, path: Path, source: str) -> None:
    """Write ``profiles`` in the format :func:`load_profiles` reads."""
    doc = {
        "gpu": profiles.gpu,
        "context_bytes": profiles.context_bytes,
        "source": source,
        "models": [_profile_doc(p) for p in sorted(profiles, key=lambda p: p.model)],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")


def _profile_doc(p: ModelProfile) -> dict[str, Any]:
    resize = {k: v for k, v in asdict(p.spec.resize).items() if v != getattr(NO_RESIZE, k)}
    return {
        "model": str(p.model),
        "spec": {
            "max_batch": p.spec.max_batch,
            "autoregressive": p.spec.autoregressive,
            "resize": resize,
        },
        "weights_bytes": p.weights_bytes,
        "load_ns": p.load_ns,
        "evict_ns": p.evict_ns,
        "activation": {
            "base_bytes": p.act_base_bytes,
            "per_item_bytes": p.act_per_item_bytes,
            "per_px_bytes": p.act_per_px_bytes,
        },
        "run": {
            "base_ns": p.run_base_ns,
            "per_item_ns": p.run_per_item_ns,
            "per_px_ns": p.run_per_px_ns,
            "per_out_ns": p.run_per_out_ns,
        },
        **(
            {}
            if p.output is None
            else {"output": {"intercept": p.output.intercept, "coef": dict(p.output.coef)}}
        ),
    }


def _profile(m: Mapping[str, Any]) -> ModelProfile:
    spec = m["spec"]
    act, run = m["activation"], m["run"]
    return ModelProfile(
        model=ModelKey.parse(str(m["model"])),
        spec=AdapterSpec(
            max_batch=int(spec["max_batch"]),
            resize=InputResize(**spec.get("resize", {})),
            autoregressive=bool(spec.get("autoregressive", False)),
        ),
        weights_bytes=int(m["weights_bytes"]),
        load_ns=int(m["load_ns"]),
        evict_ns=int(m["evict_ns"]),
        act_base_bytes=int(act["base_bytes"]),
        act_per_item_bytes=float(act["per_item_bytes"]),
        act_per_px_bytes=float(act["per_px_bytes"]),
        run_base_ns=int(run["base_ns"]),
        run_per_item_ns=float(run["per_item_ns"]),
        run_per_px_ns=float(run["per_px_ns"]),
        run_per_out_ns=float(run.get("per_out_ns", 0.0)),
        output=_output_model(m.get("output")),
    )


def _output_model(raw: Mapping[str, Any] | None) -> OutputModel | None:
    if raw is None:
        return None
    coef = {str(k): float(v) for k, v in raw["coef"].items()}
    return OutputModel(float(raw["intercept"]), coef)


def _read(path: Path) -> Mapping[str, Any]:
    raw = yaml.safe_load(path.read_text())
    if not isinstance(raw, Mapping):
        raise ConfigError(f"{path}: expected a mapping at the top level")
    return raw


def _mapping(raw: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    value = raw[key]
    if not isinstance(value, Mapping):
        raise ConfigError(f"'{key}' must be a mapping")
    return value

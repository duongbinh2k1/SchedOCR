"""What is wrong with a node's configuration is found before any process starts."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

import fakes
from node_support import PROFILES
from schedocr.config.loader import Catalog, load_catalog, save_profiles
from schedocr.core.errors import ConfigError
from schedocr.core.kinds import TaskKind
from schedocr.models.base import runtime_of
from schedocr.node import build
from schedocr.node.build import NodeConfig, start_node


def test_a_catalog_s_models_run_on_one_runtime(tmp_path: Path) -> None:
    assert runtime_of(load_catalog(fakes.fake_catalog(tmp_path / "models.yaml"))) == "fake"


@pytest.mark.parametrize(
    ("change", "told"),
    [
        ({"adapter": "none"}, "none"),
        ({"options": {}}, "cannot be built"),
        ({"options": {"kind": "table"}}, "is for table"),
        ({"runtime": "paddle"}, "on runtime paddle"),
    ],
)
def test_a_catalog_entry_that_its_adapter_does_not_fit_is_refused(
    tmp_path: Path, change: Mapping[str, Any], told: str
) -> None:
    catalog = load_catalog(fakes.fake_catalog(tmp_path / "models.yaml"))
    key = catalog.use[TaskKind.LAYOUT]
    models = {**catalog.models, key: replace(catalog.models[key], **change)}
    with pytest.raises(ConfigError, match=told):
        runtime_of(replace(catalog, models=models))


class OtherRuntimeModel(fakes.FakeModel):
    runtime = "other"


@pytest.mark.parametrize(("all_models", "told"), [(False, "one runtime"), (True, "unknown")])
def test_models_of_two_runtimes_or_of_an_unknown_one_are_refused(
    tmp_path: Path, all_models: bool, told: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    catalog = load_catalog(fakes.fake_catalog(tmp_path / "models.yaml"))

    def build_adapter(name: str, options: Mapping[str, Any]) -> fakes.FakeModel:
        return OtherRuntimeModel(options) if name == "other" else fakes.FakeModel(options)

    monkeypatch.setattr("schedocr.models.base.build_adapter", build_adapter)
    models = {
        key: replace(entry, adapter="other", runtime="other")
        if all_models or key.kind is TaskKind.LAYOUT
        else entry
        for key, entry in catalog.models.items()
    }
    with pytest.raises(ConfigError, match=told):
        runtime_of(Catalog(catalog.workflow, models, catalog.use))


@pytest.mark.parametrize(
    ("gpu", "warned"), [("another GPU 8GB", True), (PROFILES.gpu, False), (None, False)]
)
def test_a_profile_of_another_gpu_is_told(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    gpu: str | None,
    warned: bool,
) -> None:
    class StartedError(Exception):
        pass

    def stop(*args: object) -> Callable[..., object]:
        raise StartedError

    monkeypatch.setattr(build, "gpu_label", lambda device: gpu)
    monkeypatch.setattr(build, "ProcessPool", stop)
    profile = tmp_path / "profile.yaml"
    save_profiles(PROFILES, profile, "t")
    cfg = NodeConfig(fakes.fake_catalog(tmp_path / "models.yaml"), profile, 1 << 30)
    with pytest.raises(StartedError), start_node(cfg, lambda page: None):  # type: ignore[arg-type, return-value]
        pass
    assert ("was measured on test, but this GPU is another GPU 8GB" in caplog.text) == warned

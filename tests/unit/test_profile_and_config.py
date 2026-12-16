from __future__ import annotations

from pathlib import Path

import pytest

from helpers import profile
from schedocr.config.loader import load_catalog, load_profiles
from schedocr.core.errors import ConfigError
from schedocr.core.kinds import ModelKey, TaskKind
from schedocr.core.profile import ProfileSet


def test_costs_are_linear_in_items_pixels_and_output_length() -> None:
    p = profile()
    assert p.activation_bytes(n=4, batch_px=100) == 10 + 8 + 50
    assert p.run_ns(n=4, batch_px=100) == 100 + 40 + 100
    assert p.run_ns(n=4, batch_px=100, max_out=10) == 100 + 40 + 100 + 50


def test_a_profile_set_finds_models_by_kind_and_rejects_duplicates() -> None:
    a, b = profile(TaskKind.FORMULA, "a"), profile(TaskKind.FORMULA, "b")
    ps = ProfileSet("gpu", 200, [a, b, profile(TaskKind.LAYOUT, "l")])
    assert ps.models_for(TaskKind.FORMULA) == (a.model, b.model)
    assert ps[a.model] is a and len(ps) == 3
    with pytest.raises(KeyError, match="no profile"):
        ps[ModelKey(TaskKind.TABLE, "t")]
    with pytest.raises(ValueError):
        ProfileSet("gpu", 0, [a, a])


CATALOG = """
workflow: ppstructure-v3
models:
  formula/pp-formulanet-plus-l: {adapter: paddle-formula, runtime: paddle, options: {x: 1}}
  layout/pp-doclayout-plus-l: {adapter: paddle-layout, runtime: paddle}
use: {formula: pp-formulanet-plus-l, layout: pp-doclayout-plus-l}
"""

PROFILE = """
gpu: test
context_bytes: 1000
models:
  - model: formula/pp-formulanet-plus-l
    spec: {max_batch: 8, autoregressive: true}
    weights_bytes: 10
    load_ns: 20
    evict_ns: 1
    activation: {base_bytes: 1, per_item_bytes: 2, per_px_bytes: 0.5}
    run: {base_ns: 3, per_item_ns: 4, per_px_ns: 0, per_out_ns: 9}
"""


def test_catalog_and_profiles_load_from_yaml(tmp_path: Path) -> None:
    (tmp_path / "models.yaml").write_text(CATALOG)
    (tmp_path / "profile.yaml").write_text(PROFILE)
    catalog = load_catalog(tmp_path / "models.yaml")
    formula = ModelKey(TaskKind.FORMULA, "pp-formulanet-plus-l")
    assert catalog.use[TaskKind.FORMULA] == formula
    assert catalog.models[formula].options == {"x": 1}
    profiles = load_profiles(tmp_path / "profile.yaml")
    assert profiles[formula].spec.autoregressive
    assert profiles[formula].run_per_out_ns == 9.0


def test_a_catalog_must_use_models_it_lists(tmp_path: Path) -> None:
    (tmp_path / "models.yaml").write_text(CATALOG.replace("use: {formula", "use: {table"))
    with pytest.raises(ConfigError):
        load_catalog(tmp_path / "models.yaml")


def test_saved_profiles_load_back_unchanged(tmp_path: Path) -> None:
    from schedocr.config.loader import save_profiles
    from schedocr.core.spec import InputResize

    rec = profile(TaskKind.TEXT_REC, "r", resize=InputResize(height=48, min_width=320))
    formula = profile(TaskKind.FORMULA, "f", autoregressive=True)
    save_profiles(ProfileSet("gpu", 123, [rec, formula]), tmp_path / "p.yaml", source="test")
    back = load_profiles(tmp_path / "p.yaml")
    assert back.context_bytes == 123 and back[rec.model] == rec and back[formula.model] == formula

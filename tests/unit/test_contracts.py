from __future__ import annotations

import pytest

from schedocr.core.contracts import FormulaOutput, LayoutOutput, check_output
from schedocr.core.kinds import TaskKind
from schedocr.core.registry import Registry
from schedocr.core.spec import AdapterSpec, InputResize


def test_outputs_are_checked_against_their_kind() -> None:
    out = FormulaOutput("x^2", output_tokens=5)
    assert check_output(TaskKind.FORMULA, out) is out
    with pytest.raises(TypeError):
        check_output(TaskKind.LAYOUT, out)
    assert LayoutOutput(()).output_tokens == 0


def test_text_lines_resize_to_a_fixed_height_and_pad_to_the_widest() -> None:
    rec = InputResize(height=48, min_width=320, max_width=3200)
    assert rec.resized(100, 48) == (320, 48)  # min width
    assert rec.resized(1000, 24) == (2000, 48)
    assert rec.resized(10000, 48) == (3200, 48)  # max width
    assert rec.batch_px([(1000, 24), (100, 48)]) == 2 * 2000 * 48
    assert rec.batch_px([]) == 0


def test_pages_scale_down_to_a_maximum_side() -> None:
    det = InputResize(max_side=1280)
    assert det.resized(2560, 1280) == (1280, 640)
    assert det.resized(800, 600) == (800, 600)
    with pytest.raises(ValueError):
        InputResize(max_side=1, height=1)
    with pytest.raises(ValueError):
        AdapterSpec(max_batch=0)


def test_registry_names_are_unique_and_unknown_names_say_what_is_known() -> None:
    reg: Registry[object] = Registry("thing")
    reg.register("a")(object)
    with pytest.raises(ValueError):
        reg.register("a")(object)
    assert "a" in reg and list(reg) == ["a"]
    with pytest.raises(KeyError, match="known: a"):
        reg.get("b")

"""Every model of the catalog passes the adapter contract (needs the GPU and the weights)."""

from __future__ import annotations

import pytest

from contract_support import CATALOG, in_fresh_process
from schedocr.config.loader import load_catalog

pytestmark = pytest.mark.gpu

MODELS = sorted(str(key) for key in load_catalog(CATALOG).models)


@pytest.mark.parametrize("key", MODELS)
def test_the_adapter_meets_its_contract(key: str) -> None:
    assert in_fresh_process("_contract", key) == []


def test_an_oom_leaves_the_model_usable() -> None:
    # a batch of 8 formulas does not fit 2 GiB next to the model's weights; one formula does
    # (text recognition resizes every line to 48 px high, so it never runs out at this size)
    problems = in_fresh_process("_oom", "formula/pp-formulanet-plus-l", 2.0, 8, 4)
    assert problems == []

"""Test plugin: a workflow whose assembler never returns (a hung assembly process)."""

from __future__ import annotations

import time
from typing import Any

from fakes import FakeWorkflow
from schedocr.workflow.base import workflows


class _Hang:
    def assemble(self, page: Any, image: Any, *, final: bool = False) -> Any:
        time.sleep(3600)


@workflows.register("ppstructure-hang")
class HangWorkflow(FakeWorkflow):
    name = "ppstructure-hang"

    def assembler(self) -> Any:
        return _Hang()

"""Test plugin: a workflow whose pages take 2 s to assemble (a job surely in flight)."""

from __future__ import annotations

import time
from typing import Any

from fakes import FakeAssembler, FakeWorkflow
from schedocr.workflow.base import workflows

ASSEMBLY_S = 2.0


class _Slow(FakeAssembler):
    def assemble(self, page: Any, image: Any, *, final: bool = False) -> Any:
        time.sleep(ASSEMBLY_S)
        return super().assemble(page, image, final=final)


@workflows.register("ppstructure-slow")
class SlowWorkflow(FakeWorkflow):
    name = "ppstructure-slow"

    def assembler(self) -> Any:
        return _Slow()

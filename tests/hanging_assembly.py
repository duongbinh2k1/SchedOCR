"""Test plugin: workflows whose assembler never returns, for every page or for job j1's."""

from __future__ import annotations

import time
from typing import Any

from fakes import FakeAssembler, FakeWorkflow
from schedocr.workflow.base import workflows


class _Hang:
    def assemble(self, page: Any, image: Any, *, final: bool = False) -> Any:
        time.sleep(3600)


class _HangOnJ1(FakeAssembler):
    def assemble(self, page: Any, image: Any, *, final: bool = False) -> Any:
        if page.page.job_id == "j1":
            time.sleep(3600)
        return super().assemble(page, image, final=final)


@workflows.register("ppstructure-hang")
class HangWorkflow(FakeWorkflow):
    name = "ppstructure-hang"

    def assembler(self) -> Any:
        return _Hang()


@workflows.register("ppstructure-hang-j1")
class HangOnJ1Workflow(FakeWorkflow):
    name = "ppstructure-hang-j1"

    def assembler(self) -> Any:
        return _HangOnJ1()

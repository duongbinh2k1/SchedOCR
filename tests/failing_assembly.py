"""Test plugin: assemblers that take long, never return, or end their process."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

from fakes import FakeAssembler, FakeWorkflow
from schedocr.workflow.base import workflows

ASSEMBLY_S = 2.0  # long enough to catch a job in flight


class _Slow(FakeAssembler):
    def assemble(self, page: Any, image: Any, *, final: bool = False) -> Any:
        time.sleep(ASSEMBLY_S)
        return super().assemble(page, image, final=final)


class _HangsOnJ1(FakeAssembler):
    def assemble(self, page: Any, image: Any, *, final: bool = False) -> Any:
        if page.page.job_id == "j1":
            time.sleep(3600)
        return super().assemble(page, image, final=final)


class _DiesOnceAPage(FakeAssembler):
    """Exits on the first assembly of each page of j0, and on every one of j1."""

    def assemble(self, page: Any, image: Any, *, final: bool = False) -> Any:
        seen = Path(os.environ["SCHEDOCR_TEST_DIR"]) / page.page.page_id
        if page.page.job_id == "j1" or (page.page.job_id == "j0" and not seen.exists()):
            seen.touch()
            os._exit(3)
        return super().assemble(page, image, final=final)


@workflows.register("ppstructure-slow")
class SlowWorkflow(FakeWorkflow):
    name = "ppstructure-slow"

    def assembler(self) -> Any:
        return _Slow()


@workflows.register("ppstructure-hangs-on-j1")
class HangsWorkflow(FakeWorkflow):
    name = "ppstructure-hangs-on-j1"

    def assembler(self) -> Any:
        return _HangsOnJ1()


@workflows.register("ppstructure-dies")
class DiesWorkflow(FakeWorkflow):
    name = "ppstructure-dies"

    def assembler(self) -> Any:
        return _DiesOnceAPage()

"""A fake runtime and adapter, so worker logic is tested without a GPU."""

from __future__ import annotations

import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from schedocr.core.contracts import (
    FormulaOutput,
    Image,
    LayoutOutput,
    Region,
    TableOutput,
    TaskInput,
    TaskOutput,
    TextDetOutput,
    TextLine,
    TextRecOutput,
)
from schedocr.core.errors import OutOfMemory
from schedocr.core.kinds import TaskKind
from schedocr.core.spec import AdapterSpec
from schedocr.models.base import adapters
from schedocr.runtime.base import MemoryStats, Runtime, runtimes
from schedocr.runtime.budget import BudgetSplit
from schedocr.workflow.base import (
    Assembler,
    NeedsTasks,
    PageDocument,
    PageOutputs,
    TaskRequest,
    workflows,
)
from schedocr.workflow.ppstructure.workflow import PPStructureV3


@runtimes.register("fake")
class FakeRuntime:
    name = "fake"

    def __init__(self, device_index: int = 0, model_dir: object = None) -> None:
        self.used = 0
        self.peak = 0
        self.releases = 0
        self.released_while_handling = False  # an exception (and its frames) still alive
        self.budget: BudgetSplit | None = None

    @property
    def device(self) -> str:
        return "fake:0"

    def configure(self, budget: BudgetSplit | None) -> None:
        self.budget = budget

    def memory_stats(self) -> MemoryStats:
        self.peak = max(self.peak, self.used)
        limit = None if self.budget is None else self.budget.allocator_limit_bytes
        return MemoryStats(self.used, self.peak, limit, self.peak)

    def reset_peak(self) -> None:
        self.peak = 0

    def release(self) -> None:
        self.releases += 1
        self.released_while_handling |= sys.exc_info()[1] is not None


@adapters.register("fake-formula")
class FakeFormula:
    """Weights of ``weights`` bytes; a batch larger than ``fits`` runs out of memory, and so
    does loading when more than ``load_oom_above`` bytes are already in use."""

    kind = TaskKind.FORMULA
    runtime = "fake"

    def __init__(self, options: Mapping[str, Any]) -> None:
        self._weights = int(options.get("weights", 100))
        self._fits = int(options.get("fits", 4))
        self._load_oom_above = options.get("load_oom_above")
        self._runtime: FakeRuntime | None = None

    @property
    def spec(self) -> AdapterSpec:
        return AdapterSpec(max_batch=8, autoregressive=True)

    def load(self, runtime: Runtime) -> None:
        assert isinstance(runtime, FakeRuntime)
        if self._load_oom_above is not None and runtime.used > int(self._load_oom_above):
            raise OutOfMemory("loading")
        self._runtime = runtime
        runtime.used += self._weights

    def unload(self) -> None:
        assert self._runtime is not None
        self._runtime.used -= self._weights
        self._runtime = None

    def run(self, inputs: Sequence[TaskInput]) -> list[TaskOutput]:
        if len(inputs) > self._fits:
            raise OutOfMemory(f"{len(inputs)} > {self._fits}")
        return [
            FormulaOutput("x" * i.image.shape[1], output_tokens=i.image.shape[1]) for i in inputs
        ]


def fake_output(kind: TaskKind) -> TaskOutput:
    """One table, one formula and two text lines per page."""
    line = ((10, 10), (90, 10), (90, 30), (10, 30))
    match kind:
        case TaskKind.LAYOUT:
            return LayoutOutput(
                (Region((0, 0, 50, 50), "table", 1.0), Region((0, 60, 50, 90), "formula", 1.0))
            )
        case TaskKind.TEXT_DET:
            return TextDetOutput((TextLine(line, 1.0), TextLine(line, 1.0)))
        case TaskKind.TEXT_REC:
            return TextRecOutput("x", 1.0)
        case TaskKind.TABLE:
            return TableOutput(("<td>",), (), 1)
        case TaskKind.FORMULA:
            return FormulaOutput("x", 1)


class FakeModel:
    """Any kind: fixed outputs. ``die_on`` (a job id) makes the process exit when it meets
    that job; with ``die_once`` (a marker file) only the first process to meet it exits. One
    of ``hang_on`` never comes back. Loading takes ``load_s``."""

    kind: TaskKind
    runtime = "fake"

    def __init__(self, options: Mapping[str, Any]) -> None:
        self.kind = TaskKind(options["kind"])
        self._die_on = options.get("die_on")
        self._die_once = options.get("die_once")
        self._hang_on = options.get("hang_on")
        self._load_s = float(options.get("load_s", 0.0))
        self._runtime: FakeRuntime | None = None

    @property
    def spec(self) -> AdapterSpec:
        return AdapterSpec(max_batch=4)

    def load(self, runtime: Runtime) -> None:
        assert isinstance(runtime, FakeRuntime)
        time.sleep(self._load_s)
        self._runtime = runtime
        runtime.used += 100

    def unload(self) -> None:
        assert self._runtime is not None
        self._runtime.used -= 100

    def run(self, inputs: Sequence[TaskInput]) -> list[TaskOutput]:
        meets = self._die_on is not None and any(i.task.job_id == self._die_on for i in inputs)
        if meets and (self._die_once is None or _first_to_claim(Path(self._die_once))):
            import os

            os._exit(3)
        if self._hang_on is not None and any(i.task.job_id == self._hang_on for i in inputs):
            time.sleep(3600)
        return [fake_output(self.kind) for _ in inputs]


adapters.register("fake-model")(FakeModel)


def _first_to_claim(marker: Path) -> bool:
    try:
        marker.touch(exist_ok=False)
    except FileExistsError:
        return False
    return True


def fake_catalog(
    path: Path,
    die_on: str | None = None,
    die_once: Path | None = None,
    hang_on: str | None = None,
    load_s: float = 0.0,
    workflow: str = "ppstructure-v3",
    runtime: str = "fake",
) -> Path:
    """A catalog of fake models, one per kind, for the PP-StructureV3 workflow."""
    import yaml

    models = {
        f"{k}/fake": {
            "adapter": "fake-model",
            "runtime": runtime,
            "options": {
                "kind": str(k),
                **({"die_on": die_on} if die_on else {}),
                **({"die_once": str(die_once)} if die_once else {}),
                **({"hang_on": hang_on} if hang_on else {}),
                "load_s": load_s,
            },
        }
        for k in TaskKind
    }
    doc = {
        "workflow": workflow,
        "models": models,
        "use": {str(k): "fake" for k in TaskKind},
    }
    path.write_text(yaml.safe_dump(doc), encoding="utf-8")
    return path


class FakeAssembler:
    """Asks once for one extra recognition per page, then returns the recognized texts."""

    def assemble(
        self, page: PageOutputs, image: Image, *, final: bool = False
    ) -> PageDocument | NeedsTasks:
        extra = [t for t in page.tasks.values() if t.attrs.get("assembly")]
        if not extra and not final:
            return NeedsTasks((TaskRequest(TaskKind.TEXT_REC, (0, 0, 10, 10), {"assembly": True}),))
        texts = [o.text for o in page.outputs.values() if isinstance(o, TextRecOutput)]
        return PageDocument("\n".join(texts), ())


@workflows.register("ppstructure-fake")
class FakeWorkflow(PPStructureV3):
    """PP-StructureV3's task expansion with the fake assembler."""

    name = "ppstructure-fake"

    def assembler(self) -> Assembler:
        return FakeAssembler()

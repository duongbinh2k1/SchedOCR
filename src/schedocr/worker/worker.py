"""The GPU worker's logic: runs planner commands on one runtime and returns results.

Transport-free: the process loop (``worker/process.py``) feeds it messages. Page images
arrive once per page (``put_page``) and are released by ``drop_page``; a task's input is cut
from its page image by the workflow.
"""

from __future__ import annotations

import time
from collections.abc import Mapping

from schedocr.config.loader import ModelEntry
from schedocr.core.commands import (
    Command,
    Evict,
    Evicted,
    Load,
    Loaded,
    LoadOom,
    Result,
    Run,
    RunDone,
    RunOom,
    Timing,
)
from schedocr.core.contracts import Image, TaskInput, TaskOutput
from schedocr.core.errors import OutOfMemory
from schedocr.core.ids import PageId, WorkerId
from schedocr.core.kinds import ModelKey
from schedocr.core.spec import AdapterSpec
from schedocr.core.units import Clock
from schedocr.models.base import ModelAdapter, build_adapter
from schedocr.runtime.base import Runtime
from schedocr.workflow.base import Workflow


class Worker:
    def __init__(
        self,
        worker_id: WorkerId,
        runtime: Runtime,
        models: Mapping[ModelKey, ModelEntry],
        workflow: Workflow,
        clock: Clock = time.perf_counter_ns,
    ) -> None:
        self.worker_id = worker_id
        self._runtime = runtime
        self._models = models
        self._workflow = workflow
        self._clock = clock
        self._loaded: dict[ModelKey, ModelAdapter] = {}
        self._pages: dict[PageId, Image] = {}

    @property
    def loaded(self) -> frozenset[ModelKey]:
        return frozenset(self._loaded)

    def warm_up(self, model: ModelKey) -> None:
        """Load and unload ``model`` once, before taking work: the first model of a process
        pays one-off costs (importing the framework's model library, GPU library handles,
        kernel selection) that are not part of any later load."""
        if self._loaded:
            raise RuntimeError("warm up before loading anything")
        entry = self._models[model]
        adapter = build_adapter(entry.adapter, entry.options)
        adapter.load(self._runtime)
        adapter.unload()
        self._runtime.release()

    def spec(self, model: ModelKey) -> AdapterSpec:
        """The loaded model's spec (the profiling tool copies it into the profile)."""
        return self._adapter(model).spec

    def put_page(self, page_id: PageId, image: Image) -> None:
        self._pages[page_id] = image

    def drop_page(self, page_id: PageId) -> None:
        self._pages.pop(page_id, None)

    def handle(self, command: Command) -> Result:
        if command.worker != self.worker_id:
            raise ValueError(f"{command} is for {command.worker}, not {self.worker_id}")
        match command:
            case Load():
                return self._load(command)
            case Evict():
                return self._evict(command)
            case Run():
                return self._run(command)

    def _load(self, cmd: Load) -> Loaded | LoadOom:
        if cmd.model in self._loaded:
            raise ValueError(f"{cmd.model} is already loaded on {self.worker_id}")
        entry = self._models[cmd.model]
        adapter = build_adapter(entry.adapter, entry.options)
        if adapter.runtime != self._runtime.name:
            raise ValueError(
                f"{cmd.model} needs runtime {adapter.runtime}, not {self._runtime.name}"
            )
        start, before = self._clock(), self._runtime.memory_stats().used_bytes
        try:
            adapter.load(self._runtime)
        except OutOfMemory:  # the adapter has let go of what it had loaded
            failed = True
        else:
            failed = False
        if failed:
            # released only now: until the except block ends, the exception's traceback
            # still holds the frames, and with them the half-built model
            self._runtime.release()
            return LoadOom(self.worker_id, cmd.model)
        self._loaded[cmd.model] = adapter
        elapsed = self._clock() - start
        weights = max(0, self._runtime.memory_stats().used_bytes - before)
        return Loaded(self.worker_id, cmd.model, weights, Timing(elapsed, elapsed, 0))

    def _evict(self, cmd: Evict) -> Evicted:
        start = self._clock()
        self._adapter(cmd.model).unload()
        del self._loaded[cmd.model]
        self._runtime.release()
        elapsed = self._clock() - start
        return Evicted(self.worker_id, cmd.model, Timing(elapsed, elapsed, 0))

    def _run(self, cmd: Run) -> RunDone | RunOom:
        adapter = self._adapter(cmd.model)
        start = self._clock()
        inputs = [
            TaskInput(t, self._workflow.input_image(t, self._page(t.page_id))) for t in cmd.tasks
        ]
        self._runtime.reset_peak()
        compute_start = self._clock()
        try:
            outputs: list[TaskOutput] | None = adapter.run(inputs)
        except OutOfMemory:
            outputs = None
        if outputs is None:
            self._runtime.release()  # after the except block, as in _load
            return RunOom(self.worker_id, cmd.model, cmd.tasks)
        end = self._clock()
        if len(outputs) != len(cmd.tasks):
            raise RuntimeError(f"{cmd.model}: {len(cmd.tasks)} inputs gave {len(outputs)} outputs")
        by_task = {t.task_id: out for t, out in zip(cmd.tasks, outputs, strict=True)}
        memory = self._runtime.memory_stats()
        return RunDone(
            self.worker_id,
            cmd.model,
            by_task,
            Timing(end - start, end - compute_start, compute_start - start),
            memory.peak_bytes,
            memory.reserved_peak_bytes,
        )

    def _adapter(self, model: ModelKey) -> ModelAdapter:
        try:
            return self._loaded[model]
        except KeyError:
            raise ValueError(f"{model} is not loaded on {self.worker_id}") from None

    def _page(self, page_id: PageId) -> Image:
        try:
            return self._pages[page_id]
        except KeyError:
            raise ValueError(f"page {page_id} was never sent to {self.worker_id}") from None

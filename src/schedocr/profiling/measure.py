"""Measuring a model's costs on the worker's own code path, so the profile describes the
system as it runs.

Memory: the allocator keeps what a run reserved until ``release()``, so device use right
after a run minus device use before it (both settled) is the run's activation peak, with no
sampling during the run. NVML lags allocations on WSL2, hence the settle delay.
"""

from __future__ import annotations

import statistics
import time
from collections.abc import Sequence
from dataclasses import dataclass

from schedocr.core.commands import Evict, Evicted, Load, Loaded, Run, RunDone, RunOom
from schedocr.core.jobs import Task
from schedocr.core.kinds import ModelKey
from schedocr.core.spec import AdapterSpec
from schedocr.runtime.base import Runtime
from schedocr.worker.worker import Worker

SETTLE_S = 0.5


def load_model(worker: Worker, model: ModelKey) -> Loaded:
    """Load ``model``; profiling has no use for a model that does not load."""
    loaded = worker.handle(Load(worker.worker_id, model))
    if not isinstance(loaded, Loaded):
        raise RuntimeError(f"{model} does not load within the profiling budget")
    return loaded


@dataclass(frozen=True, slots=True)
class LoadSample:
    load_ns: int
    evict_ns: int
    weights_bytes: int


@dataclass(frozen=True, slots=True)
class RunSample:
    n: int
    batch_px: int
    max_out: int  # longest output of the batch, in decoding steps
    run_ns: int  # median compute time over the repeats
    activation_bytes: int  # largest over the repeats
    oom: bool = False


class Profiler:
    def __init__(self, worker: Worker, runtime: Runtime, settle_s: float = SETTLE_S) -> None:
        self._worker = worker
        self._runtime = runtime
        self._settle_s = settle_s

    def settled_used(self, release: bool = True) -> int:
        if release:
            self._runtime.release()
        time.sleep(self._settle_s)
        return self._runtime.memory_stats().used_bytes

    def context_bytes(self) -> int:
        """Device memory the worker holds with no model loaded, once it has run one (CUDA
        context, kernels, library handles): the fixed cost of a worker."""
        if self._worker.loaded:
            raise RuntimeError("measure the context with no model loaded")
        return self.settled_used()

    def load_cycles(self, model: ModelKey, repeats: int) -> list[LoadSample]:
        samples = []
        for _ in range(repeats):
            before = self.settled_used()
            loaded = load_model(self._worker, model)
            weights = self.settled_used() - before
            evicted = self._worker.handle(Evict(self._worker.worker_id, model))
            assert isinstance(evicted, Evicted)
            samples.append(LoadSample(loaded.timing.wall_ns, evicted.timing.wall_ns, weights))
        return samples

    def run_samples(
        self, model: ModelKey, batches: Sequence[tuple[Task, ...]], spec: AdapterSpec, repeats: int
    ) -> list[RunSample]:
        """Each batch once to warm its shape, then ``repeats`` measured runs. The model must
        be loaded; batches after the first OOM of a given size are still tried."""
        samples = []
        for batch in batches:
            px = spec.resize.batch_px([(t.width, t.height) for t in batch])
            if isinstance(self._run(model, batch), RunOom):
                samples.append(RunSample(len(batch), px, 0, 0, 0, oom=True))
                continue
            times, peaks, outs = [], [], []
            for _ in range(repeats):
                base = self.settled_used()
                result = self._run(model, batch)
                if isinstance(result, RunOom):
                    break
                times.append(result.timing.compute_ns)
                peaks.append(self.settled_used(release=False) - base)
                outs.append(max(o.output_tokens for o in result.outputs.values()))
            if not times:
                samples.append(RunSample(len(batch), px, 0, 0, 0, oom=True))
                continue
            samples.append(
                RunSample(len(batch), px, max(outs), round(statistics.median(times)), max(peaks))
            )
        self._runtime.release()
        return samples

    def _run(self, model: ModelKey, batch: tuple[Task, ...]) -> RunDone | RunOom:
        result = self._worker.handle(Run(self._worker.worker_id, model, batch))
        assert isinstance(result, (RunDone, RunOom))
        return result

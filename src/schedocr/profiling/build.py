"""From measurements to a model profile."""

from __future__ import annotations

import statistics
from collections.abc import Sequence
from dataclasses import dataclass

from schedocr.core.commands import Evict, Load
from schedocr.core.jobs import Task
from schedocr.core.kinds import ModelKey
from schedocr.core.profile import ModelProfile
from schedocr.core.spec import AdapterSpec
from schedocr.profiling.fit import CostFit, fit_cost, pick_max_batch
from schedocr.profiling.inputs import batches
from schedocr.profiling.measure import LoadSample, Profiler, RunSample
from schedocr.worker.worker import Worker

BATCH_SIZES = (1, 2, 4, 8, 16, 32)


@dataclass(frozen=True, slots=True)
class ModelReport:
    """What a profile was fitted from, kept so it can be inspected or refitted offline."""

    model: ModelKey
    loads: tuple[LoadSample, ...]
    samples: tuple[RunSample, ...]
    activation: CostFit
    run_time: CostFit

    @property
    def ooms(self) -> int:
        return sum(s.oom for s in self.samples)


def profile_model(
    profiler: Profiler,
    worker: Worker,
    model: ModelKey,
    tasks: Sequence[Task],
    *,
    load_repeats: int = 3,
    run_repeats: int = 3,
    batches_total: int = 18,
) -> tuple[ModelProfile, ModelReport]:
    """Load/evict cycles, then a sweep of batch sizes up to the adapter's ``max_batch`` over
    ``tasks``; the profile's ``max_batch`` is the largest size that still pays off."""
    loads = profiler.load_cycles(model, load_repeats)
    worker.handle(Load(worker.worker_id, model))
    spec = worker.spec(model)
    sizes = [n for n in BATCH_SIZES if n <= spec.max_batch]
    samples = profiler.run_samples(model, batches(tasks, sizes, batches_total), spec, run_repeats)
    worker.handle(Evict(worker.worker_id, model))
    ok = [s for s in samples if not s.oom]
    if not ok:
        raise RuntimeError(f"{model}: every batch ran out of memory")
    activation = _fit(ok, [s.activation_bytes for s in ok], use_out=False)
    run_time = _fit(ok, [s.run_ns for s in ok], use_out=spec.autoregressive)
    item_px = statistics.median(s.batch_px / s.n for s in ok)
    item_out = statistics.median(s.max_out for s in ok if s.n == 1) if spec.autoregressive else 0
    max_batch = pick_max_batch(run_time, sorted({s.n for s in ok}), item_px, item_out)
    profile = ModelProfile(
        model=model,
        spec=AdapterSpec(max_batch, spec.resize, spec.autoregressive),
        weights_bytes=round(statistics.median(x.weights_bytes for x in loads)),
        load_ns=round(statistics.median(x.load_ns for x in loads)),
        evict_ns=round(statistics.median(x.evict_ns for x in loads)),
        act_base_bytes=round(activation.base),
        act_per_item_bytes=activation.per_item,
        act_per_px_bytes=activation.per_px,
        run_base_ns=round(run_time.base),
        run_per_item_ns=run_time.per_item,
        run_per_px_ns=run_time.per_px,
        run_per_out_ns=run_time.per_out,
    )
    report = ModelReport(model, tuple(loads), tuple(samples), activation, run_time)
    return profile, report


def _fit(samples: Sequence[RunSample], cost: Sequence[int], *, use_out: bool) -> CostFit:
    return fit_cost(
        [s.n for s in samples],
        [s.batch_px for s in samples],
        [s.max_out for s in samples],
        cost,
        use_out=use_out,
    )

"""A profiling session: one worker on a fresh runtime measures every model the catalog
uses, on inputs taken from real pages, and the result is saved as a profile."""

from __future__ import annotations

import importlib
import json
import logging
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from schedocr.config import defaults
from schedocr.config.loader import Catalog, load_catalog, load_profiles, save_profiles
from schedocr.core.commands import Evict, Run
from schedocr.core.ids import WorkerId
from schedocr.core.jobs import Task
from schedocr.core.kinds import ModelKey, TaskKind
from schedocr.core.profile import ModelProfile, ProfileSet
from schedocr.core.units import GIB, MIB
from schedocr.profiling.build import ModelReport, profile_model
from schedocr.profiling.inputs import collect_tasks, page_paths
from schedocr.profiling.measure import Profiler, load_model
from schedocr.runtime.base import Runtime, runtimes
from schedocr.runtime.budget import BudgetSplit
from schedocr.worker.worker import Worker
from schedocr.workflow.base import Workflow, workflows

log = logging.getLogger(__name__)

# Measured under an allocator limit, so an input too large fails with OOM instead of spilling
# into system memory; the context estimate only has to be generous.
PROFILE_BUDGET_BYTES = 12 * GIB
CONTEXT_ESTIMATE_BYTES = 300 * MIB
# Per kind: enough inputs for the largest batch sizes without sweeping every crop.
MAX_TASKS_PER_KIND = 400


@dataclass(frozen=True, slots=True)
class SessionConfig:
    catalog: Path
    pages: Path
    out: Path
    gpu: str
    min_pages: int = 30
    min_per_kind: int = 24
    seed: int = 0
    device_index: int = 0
    model_dir: Path = defaults.MODEL_DIR
    runtime: str = "paddle"
    plugins: tuple[str, ...] = ()  # extra plugin modules (another runtime or adapters)
    kinds: tuple[TaskKind, ...] = ()  # empty: every kind the workflow has


def run_session(cfg: SessionConfig) -> list[ModelReport]:
    """Must run in a fresh process: the runtime is configured before Paddle is imported.

    With ``kinds``, only those kinds are measured again and replace theirs in the existing
    profile ``out``; its context, measured after every model ran, is kept."""
    if cfg.kinds:
        if not cfg.out.exists():
            raise FileNotFoundError(f"{cfg.out}: profiling some kinds updates an existing profile")
        if (gpu := load_profiles(cfg.out).gpu) != cfg.gpu:
            raise ValueError(f"{cfg.out} is labelled {gpu!r}, not --gpu {cfg.gpu!r}")
    catalog, workflow, runtime = _start(cfg)
    worker = Worker(WorkerId("profiler"), runtime, catalog.models, workflow)
    profiler = Profiler(worker, runtime)

    tasks, pages = collect_tasks(
        worker,
        workflow,
        catalog.use,
        page_paths(cfg.pages, cfg.seed),
        min_pages=cfg.min_pages,
        min_per_kind=cfg.min_per_kind,
    )
    log.info("inputs from %d pages: %s", pages, {k.value: len(v) for k, v in tasks.items()})
    _check_inputs(tasks, cfg.kinds or tuple(workflow.kinds), pages)

    profiles: list[ModelProfile] = []
    reports: list[ModelReport] = []
    for kind in cfg.kinds or tuple(sorted(workflow.kinds)):
        model = catalog.use[kind]
        inputs = tasks[kind][:: max(1, len(tasks[kind]) // MAX_TASKS_PER_KIND)]
        log.info("profiling %s on %d inputs", model, len(inputs))
        profile, report = profile_model(profiler, worker, model, inputs)
        profiles.append(profile)
        reports.append(report)
    source = f"schedocr profile: {pages} pages from {cfg.pages.name}, seed {cfg.seed}"
    if cfg.kinds:
        _update(cfg.out, profiles, reports, source)
        return reports
    # Only now has every model run: library handles and workspaces they create stay with
    # the worker after eviction and belong to its fixed cost.
    context = profiler.context_bytes()
    _save(ProfileSet(cfg.gpu, context, profiles), cfg.out, source, reports)
    return reports


def _check_inputs(
    tasks: Mapping[TaskKind, Sequence[Task]], kinds: Iterable[TaskKind], pages: int
) -> None:
    if missing := sorted(k.value for k in kinds if not tasks.get(k)):
        raise ValueError(f"no input for {', '.join(missing)} in {pages} pages: give more pages")


def _save(
    profiles: ProfileSet,
    out: Path,
    source: str,
    reports: Sequence[ModelReport],
    other: Sequence[str] = (),
) -> None:
    """The profile and its raw samples (plus ``other`` sample lines kept from before): both
    written whole first, then put in place one right after the other."""
    out.parent.mkdir(parents=True, exist_ok=True)
    samples = samples_path(out)
    partial = samples.with_name(samples.name + ".partial")
    try:
        save_samples(reports, partial)
        with partial.open("a", encoding="utf-8") as f:
            f.writelines(ln + "\n" for ln in other)
        save_profiles(profiles, out, source)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    partial.replace(samples)


def _update(
    out: Path, profiles: Sequence[ModelProfile], reports: Sequence[ModelReport], source: str
) -> None:
    """Replace the profiles (and raw samples) of the re-measured kinds in an existing profile."""
    import yaml

    kinds = {p.model.kind for p in profiles}
    old = load_profiles(out)
    kept = [p for p in old if p.model.kind not in kinds]
    old_source = str(yaml.safe_load(out.read_text(encoding="utf-8")).get("source", ""))
    samples = samples_path(out)
    lines = samples.read_text(encoding="utf-8").splitlines() if samples.exists() else []
    # read and checked before anything is written
    other = [ln for ln in lines if ModelKey.parse(json.loads(ln)["model"]).kind not in kinds]
    names = ", ".join(sorted(k.value for k in kinds))
    _save(
        ProfileSet(old.gpu, old.context_bytes, [*kept, *profiles]),
        out,
        f"{old_source}; {names} re-profiled ({source})",
        reports,
        other,
    )


def _start(cfg: SessionConfig) -> tuple[Catalog, Workflow, Runtime]:
    """The catalog, its workflow and a configured runtime, as a worker process has them."""
    from schedocr.plugins import load_builtin

    load_builtin()
    for module in cfg.plugins:
        importlib.import_module(module)
    catalog = load_catalog(cfg.catalog)
    workflow = workflows.get(catalog.workflow)()
    runtime = runtimes.get(cfg.runtime)(
        device_index=cfg.device_index, model_dir=cfg.model_dir.resolve()
    )
    runtime.configure(BudgetSplit(PROFILE_BUDGET_BYTES, CONTEXT_ESTIMATE_BYTES))
    return catalog, workflow, runtime


def samples_path(profile: Path) -> Path:
    return profile.with_suffix(".samples.jsonl")


def save_samples(reports: Sequence[ModelReport], path: Path) -> None:
    """The raw measurements behind a profile, one JSON line per load cycle or batch."""
    with path.open("w", encoding="utf-8") as f:
        for r in reports:
            for load in r.loads:
                f.write(json.dumps({"model": str(r.model), "load": asdict(load)}) + "\n")
            for sample in r.samples:
                f.write(json.dumps({"model": str(r.model), "run": asdict(sample)}) + "\n")


def measure_context(cfg: SessionConfig) -> int:
    """The worker's fixed cost alone: every model of the catalog loaded, run on one input and
    evicted, then the memory the worker still holds. Must run in a fresh process."""
    catalog, workflow, runtime = _start(cfg)
    worker = Worker(WorkerId("profiler"), runtime, catalog.models, workflow)
    tasks, pages = collect_tasks(
        worker, workflow, catalog.use, page_paths(cfg.pages, cfg.seed), min_pages=1, min_per_kind=1
    )
    _check_inputs(tasks, catalog.use, pages)
    for kind, model in catalog.use.items():
        load_model(worker, model)
        worker.handle(Run(worker.worker_id, model, (tasks[kind][0],)))
        worker.handle(Evict(worker.worker_id, model))
    return Profiler(worker, runtime).context_bytes()


def check_context_target(profile: Path) -> None:
    """Fail before measuring if the profile whose context is to be replaced cannot be read."""
    if not profile.exists():
        raise FileNotFoundError(f"{profile}: --context-only updates an existing profile")
    load_profiles(profile)


def set_context(profile: Path, context: int) -> None:
    """Replace a profile's ``context_bytes``, keeping everything else."""
    import yaml

    profiles = load_profiles(profile)
    source = str(yaml.safe_load(profile.read_text(encoding="utf-8")).get("source", ""))
    source += f"; context re-measured after every model ran ({context} B)"
    save_profiles(ProfileSet(profiles.gpu, context, list(profiles)), profile, source)

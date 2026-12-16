"""Replaying a trace: one run through planner, workers and assembly, into a result directory.

``out/`` gets ``config.json`` (the resolved run configuration), ``events.jsonl`` (every
decision and outcome), ``pages/*.md`` and ``documents.jsonl``.
"""

from __future__ import annotations

import importlib
import json
import logging
import shutil
from contextlib import ExitStack
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from schedocr.bench.memory_check import nvml_watch
from schedocr.bench.metrics import compute
from schedocr.bench.provenance import provenance
from schedocr.bench.trace import Trace
from schedocr.config.loader import load_catalog, load_profiles
from schedocr.core.ids import JobId, PageId, WorkerId
from schedocr.core.jobs import Job, Page
from schedocr.core.profile import ProfileSet
from schedocr.eventlog import EventLog, read_events
from schedocr.node.assembly import ProcessAssembly
from schedocr.node.intake import Arrival, Intake, TraceIntake
from schedocr.node.loop import Node
from schedocr.node.output import DocumentWriter
from schedocr.node.pool import ProcessPool
from schedocr.node.render import PageImages, PageRef, render
from schedocr.planner.planner import Planner, WorkerSpec
from schedocr.planner.policies import BASELINES, make_policies
from schedocr.plugins import load_builtin
from schedocr.runtime.budget import BudgetSplit, outside_allocator
from schedocr.worker.process import WorkerConfig
from schedocr.workflow.base import workflows

log = logging.getLogger(__name__)

PROFILE_COPY = "profile.yaml"


@dataclass(frozen=True, slots=True)
class RunConfig:
    out: Path
    pages_root: Path
    catalog: Path
    profile: Path
    budget_bytes: int  # per worker
    workers: int = 1
    # policy switches (planner/policies.py), e.g. a baseline's
    switches: dict[str, str] = field(default_factory=lambda: dict(BASELINES["B1"]))
    assembly_processes: int = 2
    device_index: int = 0
    model_dir: Path = Path("models")
    run_id: str = "run"
    runtime: str = "paddle"
    plugins: tuple[str, ...] = ()  # extra plugin modules for workers and assembly (tests)
    overwrite: bool = False  # replace the results already in ``out``
    extra: dict[str, Any] = field(default_factory=dict)  # recorded only (e.g. the baseline)


def replay(trace: Trace, cfg: RunConfig) -> None:
    arrivals, refs = trace_arrivals(trace, cfg.pages_root)
    run_node(cfg, TraceIntake(arrivals), refs, {"trace": dict(trace.meta)})


def run_node(
    cfg: RunConfig,
    intake: Intake,
    refs: dict[PageId, PageRef],
    meta: dict[str, Any],
    name: str = "node",
) -> None:
    """One node (planner, workers, assembly) serving ``intake`` into ``cfg.out``. ``refs``
    maps every page the intake gives to its source; the intake may add to it."""
    load_builtin()
    for module in cfg.plugins:
        importlib.import_module(module)
    catalog = load_catalog(cfg.catalog)
    measured = load_profiles(cfg.profile)
    # the planner accounts for the same fixed cost per worker as the allocator limit leaves
    overhead = outside_allocator(measured.context_bytes)
    profiles = ProfileSet(measured.gpu, overhead, list(measured))
    workflow = workflows.get(catalog.workflow)()
    worker_ids = [WorkerId(f"w{i}") for i in range(cfg.workers)]
    planner = Planner(
        workflow,
        profiles,
        catalog.use,
        [WorkerSpec(w, cfg.budget_bytes) for w in worker_ids],
        make_policies(profiles, **cfg.switches),
    )

    prepare_out(cfg.out, cfg.overwrite)
    resolved = {
        **_jsonable(asdict(cfg)),
        **meta,
        **provenance(),
        "gpu": profiles.gpu,
        "context_bytes": measured.context_bytes,
        "outside_allocator_bytes": overhead,
    }
    (cfg.out / "config.json").write_text(json.dumps(resolved, indent=2), encoding="utf-8")
    # the profile as it was: calibrated profiles are edited in place later (04-experiments §4.1)
    shutil.copyfile(cfg.profile, cfg.out / PROFILE_COPY)

    budget = BudgetSplit(cfg.budget_bytes, overhead)
    configs = [
        WorkerConfig(
            w,
            "",
            cfg.catalog.resolve(),
            budget,
            runtime=cfg.runtime,
            device_index=cfg.device_index,
            model_dir=cfg.model_dir.resolve(),
            plugins=cfg.plugins,
            warm_up=next(iter(catalog.use.values())),
        )
        for w in worker_ids
    ]
    # device memory is watched from before the workers start, so the baseline is the GPU
    # without them (04-experiments §4.1); a run without a GPU has nothing to watch
    watch = nvml_watch(cfg.out, cfg.device_index) if cfg.runtime != "fake" else None
    with ExitStack() as stack:
        if watch is not None:
            stack.enter_context(watch)
        pool = ProcessPool(configs)
        stack.callback(pool.close)
        assembly = ProcessAssembly(catalog.workflow, cfg.assembly_processes, cfg.plugins)
        stack.callback(assembly.close)
        images = PageImages(lambda page: render(refs[page.page_id]))
        stack.callback(images.close)
        assembly.warm_up()  # the workers warmed up as they started: the clock starts after both
        events = stack.enter_context(EventLog(cfg.out / "events.jsonl", cfg.run_id))
        writer = stack.enter_context(DocumentWriter(cfg.out, refs))
        Node(planner, pool, images, assembly, writer, events, name=name).serve(intake)
    if watch is not None:
        reserved = compute(read_events(cfg.out / "events.jsonl")).reserved_peak_bytes
        check = watch.check(cfg.workers, cfg.budget_bytes, reserved)
        if not check.ok:
            log.warning("%s fails the memory check: %s", cfg.out, check.as_dict())


# everything a run writes at the top of its directory, so that an overwrite leaves nothing of
# the run before (an old memory.json would decide whether the new run is reported)
RESULT_FILES = (
    "config.json",
    "events.jsonl",
    "documents.jsonl",
    "metrics.json",
    "memory.json",
    "nvidia-smi.before.txt",
    "nvidia-smi.after.txt",
    PROFILE_COPY,
)


def prepare_out(out: Path, overwrite: bool) -> None:
    """A result directory holds one run: refuse to mix runs, or clear the old one."""
    existing = [out / name for name in RESULT_FILES if (out / name).exists()]
    if existing and not overwrite:
        raise FileExistsError(f"{out} already holds a run; choose another directory or overwrite")
    for path in existing:
        path.unlink()
    if (out / "pages").is_dir():
        for md in (out / "pages").glob("*.md"):
            md.unlink()
    out.mkdir(parents=True, exist_ok=True)


def trace_arrivals(trace: Trace, root: Path) -> tuple[list[Arrival], dict[PageId, PageRef]]:
    arrivals = []
    refs: dict[PageId, PageRef] = {}
    for tj in trace.jobs:
        job_id = JobId(tj.job)
        pages = []
        for i, tp in enumerate(tj.pages):
            page = Page(PageId(f"{tj.job}-p{i}"), job_id, i, tp.width, tp.height)
            refs[page.page_id] = PageRef(root / tp.path, tp.index)
            pages.append(page)
        arrivals.append(Arrival(tj.at_ns, Job.arrive(job_id, tuple(pages), tj.at_ns)))
    return arrivals, refs


def _jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, tuple | list):
        return [_jsonable(v) for v in value]
    return value

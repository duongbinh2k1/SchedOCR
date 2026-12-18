"""Replaying a trace: one run through planner, workers and assembly, into a result directory.

``out/`` gets ``config.json`` (the resolved run configuration), ``events.jsonl`` (every
decision and outcome), ``pages/*.md`` and ``documents.jsonl``.
"""

from __future__ import annotations

import json
import logging
import shutil
from contextlib import ExitStack
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from schedocr.config.loader import load_profiles
from schedocr.core.ids import JobId, PageId
from schedocr.core.jobs import Job, Page
from schedocr.eventlog import EventLog, read_events
from schedocr.node.build import NodeConfig, start_node
from schedocr.node.output import DocumentWriter
from schedocr.node.render import PageRef, render
from schedocr.node.sinks import LogSink
from schedocr.node.sources import Arrival, ScheduledJobs
from schedocr.runtime.budget import outside_allocator
from schedocr_bench.memory_check import nvml_watch
from schedocr_bench.metrics import compute
from schedocr_bench.provenance import provenance
from schedocr_bench.trace import Trace

log = logging.getLogger(__name__)

PROFILE_COPY = "profile.yaml"


@dataclass(frozen=True, slots=True)
class RunConfig:
    node: NodeConfig
    out: Path
    pages_root: Path
    run_id: str = "run"
    # device memory sampled through the run and checked after it (04-experiments §4.1);
    # off for runs without a GPU
    watch_memory: bool = True
    overwrite: bool = False  # replace the results already in ``out``
    extra: dict[str, Any] = field(default_factory=dict)  # recorded only (e.g. the baseline)


def replay(trace: Trace, cfg: RunConfig) -> None:
    """One node (planner, workers, assembly) serving ``trace`` into ``cfg.out``."""
    arrivals, refs = trace_arrivals(trace, cfg.pages_root)
    profiles = load_profiles(cfg.node.profile)
    prepare_out(cfg.out, cfg.overwrite)
    resolved = {
        **_jsonable(asdict(cfg.node)),
        **_jsonable({k: v for k, v in asdict(cfg).items() if k != "node"}),
        "trace": dict(trace.meta),
        **provenance(),
        "gpu": profiles.gpu,
        "context_bytes": profiles.context_bytes,
        "outside_allocator_bytes": outside_allocator(profiles.context_bytes),
    }
    (cfg.out / "config.json").write_text(json.dumps(resolved, indent=2), encoding="utf-8")
    # the profile as it was, so a run stays readable if the profile is re-measured
    shutil.copyfile(cfg.node.profile, cfg.out / PROFILE_COPY)

    with ExitStack() as stack:
        # device memory is watched from before the workers start, so the baseline is the GPU
        # without them (04-experiments §4.1)
        watch = (
            stack.enter_context(nvml_watch(cfg.out, cfg.node.device_index))
            if cfg.watch_memory
            else None
        )
        node = stack.enter_context(start_node(cfg.node, lambda page: render(refs[page.page_id])))
        events = stack.enter_context(EventLog(cfg.out / "events.jsonl", cfg.run_id))
        writer = stack.enter_context(DocumentWriter(cfg.out, refs))
        node.serve(ScheduledJobs(arrivals), [LogSink(events), writer])
    if watch is not None:
        reserved = compute(read_events(cfg.out / "events.jsonl")).reserved_peak_bytes
        check = watch.check(cfg.node.workers, cfg.node.budget_bytes, reserved)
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

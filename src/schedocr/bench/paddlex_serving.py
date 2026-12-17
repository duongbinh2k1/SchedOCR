"""The industrial baseline (D-12): PaddleX serving of the PP-StructureV3 pipeline.

PaddleX's serving wraps one pipeline instance and answers one request at a time, first come
first served; a request is a job, its pages run one after another through the pipeline, which
batches only inside a page. This replays a trace the same way: the pipeline gets the same model
set as the catalog (``reference_options``), the same VRAM budget (the allocator limit, D-13),
is warmed up on one page before the clock starts, and writes the same events and Markdown as a
replay, so ``schedocr report`` and ``schedocr score`` read both.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

from schedocr.bench.memory_check import nvml_watch
from schedocr.bench.provenance import provenance
from schedocr.bench.reference import ReferenceOptions, reference_options
from schedocr.bench.replay import prepare_out
from schedocr.bench.trace import Trace, TraceJob
from schedocr.config.loader import Catalog
from schedocr.core.events import Ev, Event
from schedocr.core.jobs import deadline_ns
from schedocr.eventlog import EventLog
from schedocr.node.output import markdown_name
from schedocr.node.render import PageRef
from schedocr.runtime.budget import BudgetSplit
from schedocr.runtime.paddle import paddle_env

SYSTEM = "paddlex-serving"


def serve_trace(
    trace: Trace,
    pages_root: Path,
    catalog: Catalog,
    budget: BudgetSplit,
    out: Path,
    model_dir: Path = Path("models"),
    device_index: int = 0,
    overwrite: bool = False,
) -> None:
    jobs = sorted(trace.jobs, key=lambda j: j.at_ns)
    refs = {j.job: [PageRef(pages_root / p.path, p.index) for p in j.pages] for j in jobs}
    if any(r.path.suffix.lower() == ".pdf" for rs in refs.values() for r in rs):
        raise ValueError("the PaddleX baseline runs on page images only")
    prepare_out(out, overwrite)
    options = reference_options(catalog, device_index)
    config = {
        "system": SYSTEM,
        "budget_bytes": budget.budget_bytes,
        "allocator_limit_bytes": budget.allocator_limit_bytes,
        "options": {"init": options.init, "predict": options.predict},
        **provenance(),
    }
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    os.environ.update(paddle_env(budget, model_dir.resolve()))
    with nvml_watch(out, device_index) as watch:
        _serve(jobs, refs, options, out)
        import paddle

        reserved = int(paddle.device.cuda.max_memory_reserved(f"gpu:{device_index}"))
    watch.check(1, budget.budget_bytes, {SYSTEM: reserved})


def _serve(
    jobs: list[TraceJob], refs: dict[str, list[PageRef]], options: ReferenceOptions, out: Path
) -> None:
    from paddleocr import PPStructureV3

    pipeline = PPStructureV3(**options.init)
    pipeline.predict(str(refs[jobs[0].job][0].path), **options.predict)  # warm-up
    (out / "pages").mkdir(parents=True, exist_ok=True)

    with EventLog(out / "events.jsonl", out.name) as events:
        start = time.monotonic_ns()

        def now() -> int:
            return time.monotonic_ns() - start

        def emit(ev: Ev, ts: int, **fields: object) -> None:
            events.write(Event(ev, ts, fields))

        for job in jobs:
            wait = job.at_ns - now()
            if wait > 0:
                time.sleep(wait / 1e9)
            deadline = deadline_ns(job.at_ns, len(job.pages))
            emit(Ev.JOB_ARRIVED, job.at_ns, job=job.job, pages=len(job.pages), deadline_ns=deadline)
            try:
                for i, ref in enumerate(refs[job.job]):
                    [result] = pipeline.predict(str(ref.path), **options.predict)
                    markdown = result.markdown["markdown_texts"]
                    (out / "pages" / markdown_name(ref)).write_text(markdown, encoding="utf-8")
                    t = now()
                    emit(
                        Ev.PAGE_DONE,
                        t,
                        page=f"{job.job}-p{i}",
                        job=job.job,
                        latency_ns=t - job.at_ns,
                    )
            except Exception as e:  # an OOM or a pipeline error fails the job, as a server would
                emit(Ev.JOB_FAILED, now(), job=job.job, reason=repr(e))
                continue
            t = now()
            emit(Ev.JOB_DONE, t, job=job.job, latency_ns=t - job.at_ns, on_time=t <= deadline)
            events.flush()

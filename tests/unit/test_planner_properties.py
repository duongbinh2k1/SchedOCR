"""Properties of the planner over random runs on the real profile (03-design §3.4-3.10).

Each run: random jobs and model outputs, each model's true activations 0.8-1.6x the profile
(which the planner cannot see), 1 % transient run OOMs, 2 % load OOMs and a few worker
deaths. Whatever happens: the planner's memory accounting stays within each budget, every
job ends (done or failed), the planner never stalls with work it could run, and with OOM
recovery no job fails for an input that alone fits the most room its worker can give.
"""

from __future__ import annotations

import random
from pathlib import Path

import pytest

from schedocr.config import defaults
from schedocr.config.loader import load_catalog, load_profiles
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
    WorkerDied,
)
from schedocr.core.contracts import (
    FormulaOutput,
    LayoutOutput,
    Region,
    TableOutput,
    TaskOutput,
    TextDetOutput,
    TextLine,
    TextRecOutput,
)
from schedocr.core.errors import ConfigError
from schedocr.core.events import Ev
from schedocr.core.ids import JobId, PageId, WorkerId
from schedocr.core.jobs import Job, Page, Task
from schedocr.core.kinds import TaskKind
from schedocr.core.units import GIB
from schedocr.planner.planner import Planner, WorkerSpec
from schedocr.planner.policies import make_policies, resolve_switches
from schedocr.workflow.ppstructure.workflow import PPStructureV3

ROOT = Path(__file__).resolve().parents[2]
PROFILES = load_profiles(ROOT / defaults.PROFILE)
USE = load_catalog(ROOT / defaults.CATALOG).use
TIMING = Timing(1, 1, 0)
MAX_STEPS = 200_000


def output(task: Task, rng: random.Random) -> TaskOutput:
    w, h = task.width, task.height
    match task.kind:
        case TaskKind.LAYOUT:
            regions = []
            for _ in range(rng.randint(0, 6)):
                x, y = rng.randint(0, w - 50), rng.randint(0, h - 50)
                box = (x, y, min(w, x + rng.randint(20, 600)), min(h, y + rng.randint(20, 400)))
                regions.append(Region(box, rng.choice(["text", "table", "formula"]), 1.0))
            return LayoutOutput(tuple(regions))
        case TaskKind.TEXT_DET:
            lines = []
            for _ in range(rng.randint(0, 40)):
                x, y = rng.randint(0, w - 100), rng.randint(0, h - 40)
                lw, lh = rng.randint(10, 900), rng.randint(10, 40)
                lines.append(TextLine(((x, y), (x + lw, y), (x + lw, y + lh), (x, y + lh)), 1.0))
            return TextDetOutput(tuple(lines))
        case TaskKind.TEXT_REC:
            return TextRecOutput("x", 1.0, 5)
        case TaskKind.TABLE:
            return TableOutput(("<td>",), (), 50)
        case _:
            return FormulaOutput("x", 30)


def simulate(
    seed: int, preset: str, switches: tuple[str, ...], budget_gib: float, workers: int
) -> list[str] | None:
    rng = random.Random(seed)
    policies = make_policies(PROFILES, **resolve_switches(preset, list(switches)))
    specs = [
        WorkerSpec(WorkerId(f"w{i}"), int(budget_gib * GIB), PROFILES.context_bytes)
        for i in range(workers)
    ]
    try:
        p = Planner(PPStructureV3(), PROFILES, USE, specs, policies)
    except ConfigError:
        return None  # B0 at a budget that cannot hold every model: not run
    true_scale = {m.model: rng.uniform(0.8, 1.6) for m in PROFILES}
    arrivals = sorted(rng.randint(0, 5 * 10**9) for _ in range(rng.randint(3, 10)))
    pending = []
    for j, at in enumerate(arrivals):
        job = JobId(f"j{j}")
        pages = tuple(
            Page(PageId(f"j{j}p{i}"), job, i, rng.randint(800, 2500), rng.randint(800, 3500))
            for i in range(rng.randint(1, 4))
        )
        pending.append(Job.arrive(job, pages, at))
    jobs = {job.job_id for job in pending}
    now, deaths = 0, 0
    running: dict[WorkerId, tuple[int, Command, int]] = {}  # finish, command, free then
    ended: set[str] = set()
    failed: dict[str, str] = {}
    fits_alone: dict[int, bool] = {}  # task id -> its true need fits the most room
    for _ in range(MAX_STEPS):
        while pending and pending[0].arrival_ns <= now:
            p.submit(pending.pop(0), now)
        for c in p.step(now):
            worker = p._workers[c.worker]
            assert worker.free_bytes() >= 0, f"{c.worker} accounted over its budget"
            took = 10**6
            if isinstance(c, Load):
                took = PROFILES[c.model].load_ns
            elif isinstance(c, Run):
                prof = PROFILES[c.model]
                px = prof.spec.resize.batch_px([(t.width, t.height) for t in c.tasks])
                took = prof.run_base_ns + int(
                    prof.run_per_item_ns * len(c.tasks) + prof.run_per_px_ns * px
                )
            running[c.worker] = (now + took, c, worker.free_bytes())
        for page in p.take_ready():
            p.complete_page(page.page.page_id, now)
        for e in p.take_events():
            if e.ev in (Ev.JOB_DONE, Ev.JOB_FAILED):
                ended.add(e.fields["job"])
            if e.ev is Ev.JOB_FAILED:
                failed[e.fields["job"]] = e.fields["reason"]
        if not running:
            if pending:
                now = pending[0].arrival_ns
                continue
            assert p.idle, f"stalled with work left: {p.describe()}"
            break
        worker_id = min(running, key=lambda w: running[w][0])
        finish, c, room = running.pop(worker_id)
        now = max(now, finish)
        result: Result
        if isinstance(c, Load):
            ok = rng.random() >= 0.02
            result = Loaded(worker_id, c.model, 1, TIMING) if ok else LoadOom(worker_id, c.model)
        elif isinstance(c, Evict):
            result = Evicted(worker_id, c.model, TIMING)
        else:
            assert isinstance(c, Run)
            prof = PROFILES[c.model]
            px = prof.spec.resize.batch_px([(t.width, t.height) for t in c.tasks])
            need = prof.activation_bytes(len(c.tasks), px) * true_scale[c.model]
            if deaths < 2 and rng.random() < 0.003:
                deaths += 1
                result = WorkerDied(worker_id, "killed")
            elif need > room or rng.random() < 0.01:
                if len(c.tasks) == 1:
                    most = p._workers[worker_id].room_with_only(prof.weights_bytes)
                    fits_alone[c.tasks[0].task_id] = need <= most
                result = RunOom(worker_id, c.model, c.tasks)
            else:
                outputs = {t.task_id: output(t, rng) for t in c.tasks}
                result = RunDone(worker_id, c.model, outputs, TIMING, 0)
        p.on_result(result, now)
        if isinstance(result, WorkerDied):
            p.worker_restarted(worker_id, now)
    else:
        pytest.fail(f"no end after {MAX_STEPS} steps: {p.describe()}")
    assert ended == jobs, f"jobs that never ended: {jobs - ended}"
    needless = [
        reason
        for reason in failed.values()
        if "does not fit" in reason and fits_alone.get(int(reason.split()[0]), False)
    ]
    return needless


CASES = [
    ("B0", ()), ("B1", ()), ("P", ()), ("P", ("order=fifo",)), ("P", ("batch=fixed",)),
    ("P", ("residency=lru",)), ("P", ("oom=basic",)), ("P", ("placement=fixed",)),
]  # fmt: skip


@pytest.mark.parametrize(("preset", "switches"), CASES)
def test_every_job_ends_within_budget_without_stalling(
    preset: str, switches: tuple[str, ...]
) -> None:
    for seed in range(20):
        for budget_gib in (2.0, 3.0, 6.0):
            for workers in (1, 2):
                needless = simulate(seed, preset, switches, budget_gib, workers)
                recover = resolve_switches(preset, list(switches))["oom"] == "recover"
                if needless is not None and recover:
                    assert not needless, (seed, budget_gib, workers, needless)

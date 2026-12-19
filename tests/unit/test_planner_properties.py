"""Properties of the planner over random runs on the real profile (03-design §3.4-3.10).

Each run: random jobs and model outputs, each model's true activations 0.8-1.6x the profile
(which the planner cannot see), 1 % transient run OOMs, 2 % load OOMs, a few worker deaths
in any command (some found when the command was sent, so nothing of it ran) or while idle,
each restarted only some time later (work goes on, or waits, meanwhile), commands dropped
and jobs failed by the node, and assembly asking for more tasks. Whatever happens, by what
the workers hold (from their results, not the planner's accounting): no load goes over a
budget, nothing is loaded twice or run or evicted unloaded, and with memory-aware batching
no batch is sent that its estimate says does not fit; every job ends (done or failed), the
planner never stalls with work it could run, and with OOM recovery no job fails for an
input that alone fits the most room its worker can give.
"""

from __future__ import annotations

import math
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
from schedocr.core.kinds import ModelKey, TaskKind
from schedocr.core.units import GIB
from schedocr.planner.planner import Planner, WorkerSpec
from schedocr.planner.policies import make_policies, resolve_switches
from schedocr.workflow.base import TaskRequest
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
    chosen = resolve_switches(preset, list(switches))
    policies = make_policies(PROFILES, **chosen)
    budget = int(budget_gib * GIB)
    specs = [WorkerSpec(WorkerId(f"w{i}"), budget, PROFILES.context_bytes) for i in range(workers)]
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
    restart_at: dict[WorkerId, int] = {}  # dead workers and when the node restarts them
    running: dict[WorkerId, tuple[int, Command]] = {}  # finish, command
    # what each worker holds by the results it sent, apart from the planner's accounting
    held: dict[WorkerId, set[ModelKey]] = {s.worker_id: set() for s in specs}
    ended: set[str] = set()
    failed: dict[str, str] = {}
    fits_alone: dict[int, bool] = {}  # task id -> its true need fits the most room
    extended: set[PageId] = set()

    def free(worker: WorkerId) -> int:
        weights = sum(PROFILES[m].weights_bytes for m in held[worker])
        return budget - PROFILES.context_bytes - weights

    def kill(worker: WorkerId, result: WorkerDied) -> None:
        held[worker].clear()
        p.on_result(result, now)
        restart_at[worker] = now + rng.randint(0, 3) * 10**9

    for _ in range(MAX_STEPS):
        while pending and pending[0].arrival_ns <= now:
            p.submit(pending.pop(0), now)
        for worker_id in [w for w, at in restart_at.items() if at <= now]:
            del restart_at[worker_id]
            p.worker_restarted(worker_id, now)
        idle = [w for w in held if w not in running and w not in restart_at]
        if idle and deaths < 4 and rng.random() < 0.001:  # a worker dies while idle
            deaths += 1
            victim = rng.choice(idle)
            kill(victim, WorkerDied(victim, "killed idle"))
        acted = False  # the node did something that may give an idle worker work
        for c in p.step(now):
            took = 10**6
            if isinstance(c, Load):
                assert c.model not in held[c.worker], f"{c.model} loaded twice"
                assert PROFILES[c.model].weights_bytes <= free(c.worker), "over the budget"
                took = PROFILES[c.model].load_ns
            elif isinstance(c, Evict):
                assert c.model in held[c.worker], f"{c.model} evicted but not loaded"
            elif isinstance(c, Run):
                assert c.model in held[c.worker], f"{c.model} run but not loaded"
                prof = PROFILES[c.model]
                px = prof.spec.resize.batch_px([(t.width, t.height) for t in c.tasks])
                if chosen["batch"] == "memory" and len(c.tasks) > 1:
                    scale = policies.oom.scale(c.model)
                    estimate = math.ceil(prof.activation_bytes(len(c.tasks), px) * scale)
                    assert estimate <= free(c.worker), "a batch expected not to fit"
                if rng.random() < 0.005:  # every job of the batch failed before it was sent
                    for job_id in sorted({t.job_id for t in c.tasks}):
                        p.fail_job(job_id, "dropped", now)
                    p.command_dropped(c.worker)
                    acted = True
                    continue
                took = prof.run_base_ns + int(
                    prof.run_per_item_ns * len(c.tasks) + prof.run_per_px_ns * px
                )
            running[c.worker] = (now + took, c)
        gave_up: set[JobId] = set()
        for page in p.take_ready():
            page_id = page.page.page_id
            acted = True
            if page.page.job_id in gave_up:
                continue  # another page of its job failed it in this pass (as the node does)
            if rng.random() < 0.01:  # its assembly failed
                p.fail_job(page.page.job_id, "assembly", now)
                gave_up.add(page.page.job_id)
            elif page_id not in extended and rng.random() < 0.05:  # assembly needs more
                extended.add(page_id)
                box = (0, 0, min(300, page.page.width), min(40, page.page.height))
                p.extend_page(page_id, [TaskRequest(TaskKind.TEXT_REC, box)])
            else:
                p.complete_page(page_id, now)
        for e in p.take_events():
            if e.ev in (Ev.JOB_DONE, Ev.JOB_FAILED):
                ended.add(e.fields["job"])
            if e.ev is Ev.JOB_FAILED:
                failed[e.fields["job"]] = e.fields["reason"]
        if not running and acted:
            continue
        if not running:
            if pending or restart_at:
                now = min([j.arrival_ns for j in pending[:1]] + list(restart_at.values()))
                continue
            assert p.idle, f"stalled with work left: {p.describe()}"
            break
        worker_id = min(running, key=lambda w: running[w][0])
        finish, c = running.pop(worker_id)
        now = max(now, finish)
        result: Result
        if deaths < 4 and rng.random() < 0.004:
            deaths += 1
            # one in three: the process was found gone when the command was sent
            kill(worker_id, WorkerDied(worker_id, "killed", sent=rng.random() >= 1 / 3))
            continue
        if isinstance(c, Load):
            ok = rng.random() >= 0.02
            result = Loaded(worker_id, c.model, 1, TIMING) if ok else LoadOom(worker_id, c.model)
            if ok:
                held[worker_id].add(c.model)
        elif isinstance(c, Evict):
            result = Evicted(worker_id, c.model, TIMING)
            held[worker_id].discard(c.model)
        else:
            assert isinstance(c, Run)
            prof = PROFILES[c.model]
            px = prof.spec.resize.batch_px([(t.width, t.height) for t in c.tasks])
            need = prof.activation_bytes(len(c.tasks), px) * true_scale[c.model]
            if need > free(worker_id) or rng.random() < 0.01:
                if len(c.tasks) == 1:
                    most = budget - PROFILES.context_bytes - prof.weights_bytes
                    fits_alone[c.tasks[0].task_id] = need <= most
                result = RunOom(worker_id, c.model, c.tasks)
            else:
                outputs = {t.task_id: output(t, rng) for t in c.tasks}
                result = RunDone(worker_id, c.model, outputs, TIMING, 0)
        p.on_result(result, now)
    else:
        pytest.fail(f"no end after {MAX_STEPS} steps: {p.describe()}")
    assert ended == jobs, f"jobs that never ended: {jobs - ended}"
    # "<task id> does not fit <worker>": an input that failed alone; "<model> does not
    # fit": a model that cannot load (not an input's failure)
    needless = []
    for reason in failed.values():
        first = reason.split()[0]
        if "does not fit" in reason and first.isdigit() and fits_alone.get(int(first), False):
            needless.append(reason)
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

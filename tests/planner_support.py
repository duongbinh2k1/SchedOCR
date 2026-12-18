"""A planner driven to completion with fake results, for planner and node tests."""

from __future__ import annotations

from collections.abc import Callable

from fakes import fake_output
from helpers import profile
from schedocr.core.commands import (
    Command,
    Evict,
    Evicted,
    Load,
    Loaded,
    Result,
    Run,
    RunDone,
    RunOom,
    Timing,
)
from schedocr.core.ids import WorkerId
from schedocr.core.kinds import ModelKey, TaskKind
from schedocr.core.profile import ProfileSet
from schedocr.planner.planner import Planner, WorkerSpec
from schedocr.planner.policies import BASELINES, make_policies
from schedocr.workflow.base import PageOutputs
from schedocr.workflow.ppstructure.workflow import PPStructureV3

USE = {k: ModelKey(k, "m") for k in TaskKind}
PROFILES = ProfileSet("test", 50, [profile(k, "m", max_batch=4) for k in TaskKind])


def planner(baseline: str = "B1", budget: int = 1000, workers: int = 1) -> Planner:
    switches = BASELINES[baseline]
    policies = make_policies(PROFILES, **switches)
    specs = [WorkerSpec(WorkerId(f"w{i}"), budget, PROFILES.context_bytes) for i in range(workers)]
    return Planner(PPStructureV3(), PROFILES, USE, specs, policies)


def execute(
    cmd: Command,
    oom: Callable[[Run], bool] = lambda _: False,
    wall: Callable[[Command], int] = lambda _: 10,
) -> Result:
    t = Timing(wall(cmd), wall(cmd), 0)
    match cmd:
        case Load():
            return Loaded(cmd.worker, cmd.model, 100, t)
        case Evict():
            return Evicted(cmd.worker, cmd.model, t)
        case Run():
            if oom(cmd):
                return RunOom(cmd.worker, cmd.model, cmd.tasks)
            return RunDone(
                cmd.worker, cmd.model, {x.task_id: fake_output(x.kind) for x in cmd.tasks}, t, 0
            )


def complete_ready(p: Planner, now: int) -> list[PageOutputs]:
    """Assemble every ready page at once (a stand-in for the node's assembly)."""
    ready = p.take_ready()
    for page in ready:
        p.complete_page(page.page.page_id, now)
    return ready


def drive(
    p: Planner,
    oom: Callable[[Run], bool] = lambda _: False,
    limit: int = 1000,
    on_ready: Callable[[list[PageOutputs]], object] = lambda _: None,
    wall: Callable[[Command], int] = lambda _: 10,
) -> list[Command]:
    """Run the planner to completion, one command per worker per tick."""
    sent: list[Command] = []
    now = 0
    while not p.idle:
        commands = p.step(now)
        if not commands and p.idle:
            break  # the step failed the last job
        assert commands, "the planner stalled"
        sent += commands
        now += 10
        for cmd in commands:
            p.on_result(execute(cmd, oom, wall), now)
        on_ready(complete_ready(p, now))
        assert len(sent) < limit
    return sent

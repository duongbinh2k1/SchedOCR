from __future__ import annotations

from collections.abc import Callable

import pytest

from helpers import job, profile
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
from schedocr.core.events import Ev
from schedocr.core.ids import WorkerId
from schedocr.core.jobs import Task
from schedocr.core.kinds import ModelKey, TaskKind
from schedocr.core.profile import ProfileSet
from schedocr.planner.planner import Planner, WorkerSpec
from schedocr.planner.policies import BASELINES, make_policies
from schedocr.workflow.ppstructure.workflow import PPStructureV3

W0, W1 = WorkerId("w0"), WorkerId("w1")
USE = {k: ModelKey(k, "m") for k in TaskKind}
PROFILES = ProfileSet("test", 50, [profile(k, "m", max_batch=4) for k in TaskKind])
LINE = ((10, 10), (90, 10), (90, 30), (10, 30))


def output(task: Task) -> TaskOutput:
    """One table, one formula and two text lines per page."""
    match task.kind:
        case TaskKind.LAYOUT:
            return LayoutOutput(
                (Region((0, 0, 50, 50), "table", 1.0), Region((0, 60, 50, 90), "formula", 1.0))
            )
        case TaskKind.TEXT_DET:
            return TextDetOutput((TextLine(LINE, 1.0), TextLine(LINE, 1.0)))
        case TaskKind.TEXT_REC:
            return TextRecOutput("x", 1.0)
        case TaskKind.TABLE:
            return TableOutput(("<td>",), (), 1)
        case TaskKind.FORMULA:
            return FormulaOutput("x", 1)


def planner(baseline: str = "B2", budget: int = 1000, workers: int = 1) -> Planner:
    switches = BASELINES[baseline]
    policies = make_policies(PROFILES, switches["order"], switches["batch"], switches["residency"])
    specs = [WorkerSpec(WorkerId(f"w{i}"), budget) for i in range(workers)]
    return Planner(PPStructureV3(), PROFILES, USE, specs, policies)


def execute(cmd: Command, oom: Callable[[Run], bool] = lambda _: False) -> Result:
    t = Timing(10, 10, 0)
    match cmd:
        case Load():
            return Loaded(cmd.worker, cmd.model, 100, t)
        case Evict():
            return Evicted(cmd.worker, cmd.model, t)
        case Run():
            if oom(cmd):
                return RunOom(cmd.worker, cmd.model, cmd.tasks)
            return RunDone(cmd.worker, cmd.model, {x.task_id: output(x) for x in cmd.tasks}, t, 0)


def drive(
    p: Planner, oom: Callable[[Run], bool] = lambda _: False, limit: int = 1000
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
            p.on_result(execute(cmd, oom), now)
        assert len(sent) < limit
    return sent


def test_a_page_runs_through_the_whole_pipeline() -> None:
    p = planner()
    p.submit(job("a"), 0)
    sent = drive(p)
    [page] = p.take_finished()
    kinds = sorted(t.kind for t in page.tasks.values())
    assert kinds == sorted(
        [TaskKind.LAYOUT, TaskKind.TEXT_DET, TaskKind.TABLE, TaskKind.FORMULA]
        + [TaskKind.TEXT_REC] * 2
    )
    assert page.outputs.keys() == page.tasks.keys()
    evs = [e.ev for e in p.take_events()]
    assert evs[:2] == [Ev.JOB_ARRIVED, Ev.JOB_ADMITTED] and evs[-2:] == [Ev.PAGE_DONE, Ev.JOB_DONE]
    assert all(isinstance(c, (Load, Run)) for c in sent)  # 1000 B fits every model


def test_fifo_finishes_jobs_in_arrival_order() -> None:
    p = planner()
    for i, name in enumerate(["a", "b", "c"]):
        p.submit(job(name, pages=2, arrival_ns=i), i)
    drive(p)
    done = [e.fields["job"] for e in p.take_events() if e.ev is Ev.JOB_DONE]
    assert done == ["a", "b", "c"]


def test_batches_never_exceed_the_profile_batch_size() -> None:
    p = planner()
    p.submit(job("a", pages=5), 0)
    runs = [c for c in drive(p) if isinstance(c, Run)]
    assert max(len(r.tasks) for r in runs) == 4
    assert {t.job_id for r in runs for t in r.tasks} == {"a"}


def test_b0_loads_every_model_first_and_never_evicts() -> None:
    p = planner("B0")
    p.submit(job("a"), 0)
    sent = drive(p)
    assert all(isinstance(c, Load) for c in sent[:5]) and len({c.model for c in sent[:5]}) == 5
    assert not any(isinstance(c, Evict) for c in sent)


def test_lru_evicts_to_make_room_in_a_small_budget() -> None:
    p = planner("B2", budget=50 + 250)  # context + room for two models of 100 B
    p.submit(job("a", pages=2), 0)
    sent = drive(p)
    assert any(isinstance(c, Evict) for c in sent)
    assert len(p.take_finished()) == 2


def test_a_budget_that_fits_no_model_is_refused() -> None:
    with pytest.raises(ValueError, match="fits no model"):
        planner(budget=100)


def test_a_model_that_cannot_fit_under_b0_fails_its_job_instead_of_stalling() -> None:
    p = planner("B0", budget=50 + 250)
    p.submit(job("a"), 0)
    drive(p)
    events = p.take_events()
    assert [e.fields["job"] for e in events if e.ev is Ev.JOB_FAILED] == ["a"]
    assert p.take_finished() == []


def test_an_oom_batch_is_requeued_and_a_single_input_oom_fails_the_job() -> None:
    p = planner()
    p.submit(job("a", pages=3), 0)
    p.submit(job("b"), 1)
    # text_rec batches above 2 run out of memory, a formula of job a never fits
    drive(
        p,
        oom=lambda r: (
            (r.model.kind is TaskKind.TEXT_REC and len(r.tasks) > 2)
            or (r.model.kind is TaskKind.FORMULA and any(t.job_id == "a" for t in r.tasks))
        ),
    )
    events = p.take_events()
    assert [e.fields["job"] for e in events if e.ev is Ev.JOB_FAILED] == ["a"]
    assert [e.fields["job"] for e in events if e.ev is Ev.JOB_DONE] == ["b"]
    sizes = [e.fields["size"] for e in events if e.ev is Ev.OOM]
    assert 4 in sizes  # the first full text_rec batch, then the cap is 2


def test_work_of_a_dead_worker_moves_to_another() -> None:
    p = planner(workers=2)
    p.submit(job("a", pages=2), 0)
    killed = False
    now = 0
    while not p.idle:
        now += 10
        for cmd in p.step(now):
            if not killed and isinstance(cmd, Run) and cmd.worker == W1:
                killed = True
                p.on_result(WorkerDied(W1, "test"), now)
            else:
                p.on_result(execute(cmd), now)
    assert killed and len(p.take_finished()) == 2


def test_two_workers_share_the_work() -> None:
    p = planner(workers=2)
    p.submit(job("a", pages=4), 0)
    runs = [c for c in drive(p) if isinstance(c, Run)]
    assert {r.worker for r in runs} == {W0, W1}


def test_jobs_cannot_be_submitted_twice() -> None:
    p = planner()
    p.submit(job("a"), 0)
    with pytest.raises(ValueError, match="twice"):
        p.submit(job("a"), 0)


def test_fifo_finishes_a_page_before_starting_the_next() -> None:
    p = planner()
    p.submit(job("a", pages=3), 0)
    drive(p)
    done = [e.fields["page"] for e in p.take_events() if e.ev is Ev.PAGE_DONE]
    assert done == ["a-p0", "a-p1", "a-p2"]

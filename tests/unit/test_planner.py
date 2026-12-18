from __future__ import annotations

from collections.abc import Callable

import pytest

from fakes import fake_output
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
from schedocr.core.events import Ev, Event
from schedocr.core.ids import WorkerId
from schedocr.core.kinds import ModelKey, TaskKind
from schedocr.core.profile import ProfileSet
from schedocr.planner.planner import Planner, WorkerSpec
from schedocr.planner.policies import BASELINES, make_policies
from schedocr.workflow.base import PageOutputs, TaskRequest
from schedocr.workflow.ppstructure.workflow import PPStructureV3

W0, W1 = WorkerId("w0"), WorkerId("w1")
S = 1_000_000_000
USE = {k: ModelKey(k, "m") for k in TaskKind}
PROFILES = ProfileSet("test", 50, [profile(k, "m", max_batch=4) for k in TaskKind])


def planner(baseline: str = "B1", budget: int = 1000, workers: int = 1) -> Planner:
    switches = BASELINES[baseline]
    policies = make_policies(PROFILES, **switches)
    specs = [WorkerSpec(WorkerId(f"w{i}"), budget) for i in range(workers)]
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


def test_a_page_runs_through_the_whole_pipeline() -> None:
    p = planner()
    p.submit(job("a"), 0)
    pages: list[PageOutputs] = []
    sent = drive(p, on_ready=pages.extend)
    [page] = pages
    kinds = sorted(t.kind for t in page.tasks.values())
    assert kinds == sorted(
        [TaskKind.LAYOUT, TaskKind.TEXT_DET, TaskKind.TABLE, TaskKind.FORMULA]
        + [TaskKind.TEXT_REC] * 2
    )
    assert page.outputs.keys() == page.tasks.keys()
    evs = [e.ev for e in p.take_events()]
    assert evs[:3] == [Ev.PLACEMENT, Ev.JOB_ARRIVED, Ev.JOB_ADMITTED] and evs[-2:] == [
        Ev.PAGE_DONE,
        Ev.JOB_DONE,
    ]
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
    p = planner("B1", budget=50 + 250)  # context + room for two models of 100 B
    p.submit(job("a", pages=2), 0)
    pages: list[PageOutputs] = []
    sent = drive(p, on_ready=pages.extend)
    assert any(isinstance(c, Evict) for c in sent)
    assert len(pages) == 2


def test_a_budget_that_fits_no_model_is_refused() -> None:
    with pytest.raises(ValueError, match="fits no model"):
        planner(budget=100)


def test_a_model_that_cannot_fit_under_b0_fails_its_job_instead_of_stalling() -> None:
    p = planner("B0", budget=50 + 250)
    p.submit(job("a"), 0)
    pages: list[PageOutputs] = []
    drive(p, on_ready=pages.extend)
    events = p.take_events()
    assert [e.fields["job"] for e in events if e.ev is Ev.JOB_FAILED] == ["a"]
    assert pages == []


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


def test_fixed_batches_make_room_for_an_input_that_failed_alone() -> None:
    # P with fixed batches (the E2 ablation): text_det runs out of memory while
    # another model is resident, so the planner must evict for it rather than retry forever
    switches = {**BASELINES["P"], "batch": "fixed"}
    policies = make_policies(PROFILES, **switches)
    p = Planner(PPStructureV3(), PROFILES, USE, [WorkerSpec(W0, 50 + 1000)], policies)
    p.submit(job("a"), 0)
    resident: set[ModelKey] = set()
    ooms = now = 0
    while not p.idle:
        now += 10
        commands = p.step(now)
        assert commands, "the planner stalled"
        for cmd in commands:
            if isinstance(cmd, Load):
                resident.add(cmd.model)
            elif isinstance(cmd, Evict):
                resident.discard(cmd.model)
            elif cmd.model.kind is TaskKind.TEXT_DET and len(resident) > 1:
                ooms += 1
                p.on_result(RunOom(cmd.worker, cmd.model, cmd.tasks), now)
                continue
            p.on_result(execute(cmd), now)
        complete_ready(p, now)
        assert ooms < 10
    events = p.take_events()
    assert [e.fields["job"] for e in events if e.ev is Ev.JOB_DONE] == ["a"]
    assert ooms > 0 and any(e.ev is Ev.EVICT for e in events)


def test_work_of_a_dead_worker_moves_to_another() -> None:
    p = planner(workers=2)
    p.submit(job("a", pages=2), 0)
    killed = False
    done = 0
    now = 0
    while not p.idle:
        now += 10
        for cmd in p.step(now):
            if not killed and isinstance(cmd, Run) and cmd.worker == W1:
                killed = True
                p.on_result(WorkerDied(W1, "test"), now)
            else:
                p.on_result(execute(cmd), now)
        done += len(complete_ready(p, now))
    assert killed and done == 2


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


def test_assembly_can_ask_for_more_tasks_on_a_page() -> None:
    p = planner()
    p.submit(job("a"), 0)
    now, ready = 0, list[PageOutputs]()
    while not ready:
        now += 10
        for cmd in p.step(now):
            p.on_result(execute(cmd), now)
        ready = p.take_ready()
    [page] = ready
    request = TaskRequest(TaskKind.TEXT_REC, (5, 5, 25, 15), {"assembly": True})
    p.extend_page(page.page.page_id, [request], now)
    assert not p.idle
    [run] = p.step(now)
    assert isinstance(run, Run) and run.tasks[0].box == (5, 5, 25, 15)
    assert (run.tasks[0].width, run.tasks[0].height) == (20, 10)
    p.on_result(execute(run), now + 10)
    [again] = p.take_ready()  # ready again, with the extra output
    assert len(again.outputs) == len(page.outputs) + 1
    p.complete_page(page.page.page_id, now + 20)
    assert p.idle
    assert [e.ev for e in p.take_events()][-2:] == [Ev.PAGE_DONE, Ev.JOB_DONE]


def test_only_ready_pages_can_be_extended_or_completed() -> None:
    p = planner()
    p.submit(job("a"), 0)
    page_id = job("a").pages[0].page_id
    with pytest.raises(ValueError, match="not ready"):
        p.complete_page(page_id, 0)
    with pytest.raises(ValueError, match="not ready"):
        p.extend_page(page_id, [TaskRequest(TaskKind.TEXT_REC, (0, 0, 1, 1))], 0)


def test_memory_accounting_uses_profiled_weights_not_the_reported_ones() -> None:
    # a worker that reports 0 bytes per load (a reading taken too early) must not make the
    # planner believe every model fits: with room for two models, it still evicts
    p = planner("B1", budget=50 + 250)
    p.submit(job("a", pages=2), 0)
    sent: list[Command] = []
    now = 0
    while not p.idle:
        now += 10
        for cmd in p.step(now):
            sent.append(cmd)
            result = execute(cmd)
            if isinstance(result, Loaded):
                result = Loaded(result.worker, result.model, 0, result.timing)
            p.on_result(result, now)
        complete_ready(p, now)
    assert any(isinstance(c, Evict) for c in sent)


def test_the_full_planner_finishes_every_job_in_a_small_budget() -> None:
    p = planner("P", budget=50 + 250)  # room for two models at a time
    for i in range(3):
        p.submit(job(f"j{i}", pages=2, arrival_ns=i, size=10), i)
    sent = drive(p)
    done = [e.fields["job"] for e in p.take_events() if e.ev is Ev.JOB_DONE]
    assert sorted(done) == ["j0", "j1", "j2"]
    assert any(isinstance(c, Evict) for c in sent)


def test_an_input_that_fails_alone_is_retried_under_p() -> None:
    p = planner("P")
    p.submit(job("a", size=10), 0)
    failed: set[object] = set()

    def first_layout_fails(run: Run) -> bool:
        if run.model.kind is TaskKind.LAYOUT and "once" not in failed:
            failed.add("once")
            return True
        return False

    drive(p, oom=first_layout_fails)
    evs = [e.ev for e in p.take_events()]
    assert Ev.OOM in evs and Ev.JOB_DONE in evs and Ev.JOB_FAILED not in evs


def test_edf_lets_a_short_job_pass_a_long_one() -> None:
    p = planner("P")
    p.submit(job("long", pages=6, arrival_ns=0, size=10), 0)
    p.submit(job("short", pages=1, arrival_ns=1, size=10), 1)
    drive(p)
    done = [e.fields["job"] for e in p.take_events() if e.ev is Ev.JOB_DONE]
    assert done == ["short", "long"]


def test_automatic_placement_keeps_formulas_away_from_layout_and_detection() -> None:
    p = planner("P", workers=2)
    for i in range(4):
        p.submit(job(f"j{i}", pages=3, arrival_ns=i, size=10), i)

    def formula_is_slow(cmd: Command) -> int:
        slow = isinstance(cmd, Run) and cmd.model.kind is TaskKind.FORMULA
        return 2_000_000_000 if slow else 10

    drive(p, wall=formula_is_slow)
    events = p.take_events()
    placements = [e.fields["workers"] for e in events if e.ev is Ev.PLACEMENT]
    assert len(placements) >= 2  # shared at first, then placed
    last = placements[-1]
    formula = [w for w, kinds in last.items() if TaskKind.FORMULA in kinds]
    assert formula and all(
        TaskKind.LAYOUT not in last[w] and TaskKind.TEXT_DET not in last[w] for w in formula
    )
    assert sum(e.ev is Ev.JOB_DONE for e in events) == 4


def test_admission_rejects_jobs_that_cannot_make_it_under_overload() -> None:
    p = planner("P+admission")

    def slow(cmd: Command) -> int:
        return 3_000_000_000 if isinstance(cmd, Run) else 10  # 3 s per batch

    p.submit(job("first", pages=1, size=10), 0)
    drive(p, wall=slow)  # measures a page's GPU time
    assert p.submit(job("a", pages=4, arrival_ns=1, size=10), 1)
    for i in range(10):
        p.submit(job(f"b{i}", pages=4, arrival_ns=2 + i, size=10), 2 + i)
    events = p.take_events()
    rejected = [e.fields["job"] for e in events if e.ev is Ev.JOB_REJECTED]
    admitted = [e.fields["job"] for e in events if e.ev is Ev.JOB_ADMITTED]
    assert rejected and "a" in admitted
    assert not set(rejected) & set(admitted)
    drive(p, wall=slow)  # rejected jobs are never run, the rest finish
    done = {e.fields["job"] for e in p.take_events() if e.ev is Ev.JOB_DONE}
    assert done == set(admitted) - {"first"}


def test_the_node_report_shows_jobs_cold_start_and_speed() -> None:
    p = planner("P")
    p.submit(job("a", pages=2, size=10), 0)
    before = p.report("n1", 0)
    assert before.node == "n1" and before.page_gpu_ns is None and before.cold_ns > 0
    assert [(j.job, j.pages_left) for j in before.jobs] == [("a", 2)]
    drive(p)
    after = p.report("n1", 1)
    assert after.jobs == () and after.page_gpu_ns is not None
    workers = p.describe()["workers"]
    assert isinstance(workers, dict)
    layout_resident = any(m.startswith("layout/") for w in workers.values() for m in w["resident"])
    assert (after.cold_ns == 0) == layout_resident
    assert [w.alive for w in after.workers] == [True]


AUTOREGRESSIVE = (TaskKind.FORMULA, TaskKind.TABLE)
DECODER_PROFILES = ProfileSet(
    "test", 50, [profile(k, "m", max_batch=4, autoregressive=k in AUTOREGRESSIVE) for k in TaskKind]
)


def run_with_a_death(placement: str, workers: int, victim: str) -> tuple[Planner, list[Event]]:
    """Three 3-page jobs; ``victim`` dies on its first formula or table batch."""
    profiles = DECODER_PROFILES
    switches = {**BASELINES["P"], "placement": placement}
    specs = [WorkerSpec(WorkerId(f"w{i}"), 1000) for i in range(workers)]
    p = Planner(PPStructureV3(), profiles, USE, specs, make_policies(profiles, **switches))
    for i in range(3):
        p.submit(job(f"j{i}", pages=3), 0)
    now, killed, events = 0, False, []
    for _ in range(2000):
        if p.idle:
            break
        now += 10_000_000
        for cmd in p.step(now):
            dies = (
                isinstance(cmd, Run) and cmd.worker == victim and cmd.model.kind in AUTOREGRESSIVE
            )
            if dies and not killed:
                killed = True
                p.on_result(WorkerDied(cmd.worker, "crash"), now)
            else:
                p.on_result(execute(cmd), now)
        complete_ready(p, now)
        events += p.take_events()
    assert killed
    return p, events


@pytest.mark.parametrize(("placement", "workers", "victim"),
                         [("fixed", 2, "w0"), ("auto", 2, "w0"), ("auto", 3, "w0")])  # fmt: skip
def test_a_dead_worker_s_kinds_move_to_a_live_one_and_every_job_finishes(
    placement: str, workers: int, victim: str
) -> None:
    p, events = run_with_a_death(placement, workers, victim)
    assert p.idle
    assert sum(e.ev is Ev.JOB_DONE for e in events) == 3  # the crashed batch ran again, once


def test_a_task_that_crashes_a_worker_twice_fails_its_job_only() -> None:
    p = planner("P", workers=2)
    p.submit(job("bad", pages=1, size=10), 0)
    p.submit(job("good", pages=1, size=10), 0)
    crashed_sizes = []
    for now in range(1, 400):
        for cmd in p.step(now):
            if isinstance(cmd, Run) and any(t.job_id == "bad" for t in cmd.tasks):
                crashed_sizes.append(len(cmd.tasks))
                p.on_result(WorkerDied(cmd.worker, "crash"), now)
                p.worker_restarted(cmd.worker, now)
            else:
                p.on_result(execute(cmd), now)
        complete_ready(p, now)
        if p.idle:
            break
    events = p.take_events()
    assert [e.fields["job"] for e in events if e.ev is Ev.JOB_FAILED] == ["bad"]
    assert [e.fields["job"] for e in events if e.ev is Ev.JOB_DONE] == ["good"]
    # the first crash took both layouts down; the retry ran the bad one alone
    assert crashed_sizes == [2, 1]


def test_a_restarted_worker_takes_back_its_kinds() -> None:
    switches = {**BASELINES["B1"], "placement": "fixed"}
    specs = [WorkerSpec(WorkerId(f"w{i}"), 1000) for i in range(2)]
    policies = make_policies(DECODER_PROFILES, **switches)
    p = Planner(PPStructureV3(), DECODER_PROFILES, USE, specs, policies)

    def placed() -> dict[str, list[TaskKind]]:
        [*_, last] = [e for e in p.take_events() if e.ev is Ev.PLACEMENT]
        workers: dict[str, list[TaskKind]] = last.fields["workers"]
        return workers

    w0_kinds = placed()["w0"]  # the decoders, on their own
    p.on_result(WorkerDied(WorkerId("w0"), "crash"), 1)
    assert set(w0_kinds) <= set(placed()["w1"])  # w1 took them over
    p.worker_restarted(WorkerId("w0"), 2)
    after = placed()
    assert after["w0"] == w0_kinds and not set(w0_kinds) & set(after["w1"])


def test_an_autoregressive_kind_stays_long_batch_when_its_average_batch_is_short() -> None:
    # formula batches alternate 0.3 s and 1.2 s, so their average crosses the long-batch
    # threshold again and again; formula takes most of the GPU time. It stays long-batch,
    # so it is kept away from the head kinds and placement does not flip with its average.
    switches = {**BASELINES["P"], "placement": "auto"}
    specs = [WorkerSpec(WorkerId(f"w{i}"), 1000) for i in range(2)]
    profiles = DECODER_PROFILES
    p = Planner(PPStructureV3(), profiles, USE, specs, make_policies(profiles, **switches))
    for i in range(40):
        p.submit(job(f"j{i}", pages=3, arrival_ns=i * 2 * S), i * 2 * S)
    formula_batches = 0

    def wall(cmd: Command) -> int:
        nonlocal formula_batches
        if isinstance(cmd, Run) and cmd.model.kind is TaskKind.FORMULA:
            formula_batches += 1
            return 1_200_000_000 if formula_batches % 3 == 0 else 300_000_000
        return 10_000_000

    now = 0
    while not p.idle:
        now += 100_000_000
        for cmd in p.step(now):
            p.on_result(execute(cmd, wall=wall), now)
        complete_ready(p, now)
        assert now < 3600 * S
    placements = [e.fields["workers"] for e in p.take_events() if e.ev is Ev.PLACEMENT][1:]
    assert 1 <= len(placements) <= 3
    for workers in placements:
        assert isinstance(workers, dict)
        for kinds in workers.values():
            assert not (
                TaskKind.FORMULA in kinds and {TaskKind.LAYOUT, TaskKind.TEXT_DET} & set(kinds)
            )

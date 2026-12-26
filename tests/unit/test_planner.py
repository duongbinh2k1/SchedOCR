from __future__ import annotations

from collections.abc import Callable

import pytest

from helpers import job, profile
from planner_support import PROFILES, USE, complete_ready, drive, execute, planner
from schedocr.core.commands import (
    Command,
    Evict,
    Load,
    Loaded,
    LoadOom,
    Run,
    RunOom,
    WorkerDied,
)
from schedocr.core.errors import ConfigError
from schedocr.core.events import Ev, Event
from schedocr.core.ids import WorkerId
from schedocr.core.kinds import ModelKey, TaskKind
from schedocr.core.profile import ProfileSet
from schedocr.planner.planner import Planner, WorkerSpec
from schedocr.planner.policies import BASELINES, MAX_INPUT_OOMS, make_policies
from schedocr.workflow.base import PageOutputs, TaskRequest
from schedocr.workflow.ppstructure.workflow import PPStructureV3

W0, W1 = WorkerId("w0"), WorkerId("w1")
S = 1_000_000_000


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
    assert evs[:2] == [Ev.PLACEMENT, Ev.JOB_ARRIVED] and evs[-2:] == [
        Ev.PAGE_DONE,
        Ev.JOB_DONE,
    ]
    assert all(isinstance(c, (Load, Run)) for c in sent)  # 1000 B fits every model


@pytest.mark.parametrize(("baseline", "order"), [("B1", ["long", "short"]),
                                                  ("P", ["short", "long"])])  # fmt: skip
def test_fifo_finishes_jobs_in_arrival_order_edf_by_deadline(
    baseline: str, order: list[str]
) -> None:
    # the short job arrives second but is due first (10 s + 5 s a page)
    p = planner(baseline, budget=10_000)
    p.submit(job("long", pages=9, arrival_ns=0), 0)
    p.submit(job("short", pages=1, arrival_ns=1), 1)
    drive(p)
    done = [e.fields["job"] for e in p.take_events() if e.ev is Ev.JOB_DONE]
    assert done == order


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


def test_b0_refuses_a_budget_that_cannot_hold_every_model() -> None:
    # all-resident is defined only for budgets that hold every model at once
    with pytest.raises(ConfigError, match="residency 'all'"):
        planner("B0", budget=50 + 450)
    planner("B1", budget=50 + 450)  # one model at a time: fine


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
    p = Planner(
        PPStructureV3(),
        PROFILES,
        USE,
        [WorkerSpec(W0, 50 + 1000, PROFILES.context_bytes)],
        policies,
    )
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
    # its floor is the room it failed with: it runs again only once more is free, so
    # never twice at the same room
    assert ooms == 1 and any(e.ev is Ev.EVICT for e in events)


def _run_with_load_ooms(
    p: Planner,
    fails: Callable[[set[ModelKey]], bool],
    now: int = 0,
    worker: WorkerId | None = None,
    kind: TaskKind = TaskKind.FORMULA,
) -> list[Event]:
    """Drive ``p`` from ``now``; loading ``kind``'s model (on ``worker``, default any) runs
    out of memory when ``fails(models resident on that worker)``."""
    resident: dict[WorkerId, set[ModelKey]] = {}
    while not p.idle:
        now += 10
        commands = p.step(now)
        if not commands and p.idle:
            break
        assert commands, "the planner stalled"
        for cmd in commands:
            here = resident.setdefault(cmd.worker, set())
            oom = isinstance(cmd, Load) and cmd.model.kind is kind
            if oom and worker in (None, cmd.worker) and fails(here):
                p.on_result(LoadOom(cmd.worker, cmd.model), now)
                continue
            if isinstance(cmd, Load):
                here.add(cmd.model)
            elif isinstance(cmd, Evict):
                here.discard(cmd.model)
            p.on_result(execute(cmd), now)
        complete_ready(p, now)
        assert now < 200_000
    return p.take_events()


def test_a_load_that_runs_out_of_memory_is_retried_with_more_room() -> None:
    p = planner()
    p.submit(job("a"), 0)
    events = _run_with_load_ooms(p, lambda resident: len(resident) > 1)
    assert [e.fields["job"] for e in events if e.ev is Ev.JOB_DONE] == ["a"]
    rooms = [e.fields["room_bytes"] for e in events if e.ev is Ev.OOM and e.fields["size"] == 0]
    assert rooms and rooms == sorted(set(rooms))  # each attempt with more room than the last
    assert any(e.ev is Ev.EVICT for e in events)


def test_a_model_that_cannot_load_even_alone_fails_its_jobs_and_the_run_goes_on() -> None:
    p = planner()
    p.submit(job("a"), 0)
    p.submit(job("b"), 1)
    events = _run_with_load_ooms(p, lambda resident: True)
    failed = [e for e in events if e.ev is Ev.JOB_FAILED]
    assert {e.fields["job"] for e in failed} == {"a", "b"}
    assert all("does not fit" in e.fields["reason"] for e in failed)


def test_a_load_that_runs_out_of_memory_on_an_empty_worker_is_tried_once_more() -> None:
    p = planner(budget=PROFILES.context_bytes + 150)  # one model at a time: loads are empty
    for i in range(3):
        p.submit(job(f"j{i}"), i)
    failures = iter([True])  # the first load of formula only: transient
    events = _run_with_load_ooms(p, lambda resident: not resident and next(failures, False))
    assert [e.fields["size"] for e in events if e.ev is Ev.OOM] == [0]
    assert {e.fields["job"] for e in events if e.ev is Ev.JOB_DONE} == {"j0", "j1", "j2"}


def test_a_load_that_succeeds_resets_the_once_more_allowance() -> None:
    p = planner(budget=PROFILES.context_bytes + 150)  # one model at a time: loads are empty
    p.submit(job("a"), 0)
    first = iter([True])
    _run_with_load_ooms(p, lambda resident: not resident and next(first, False))
    p.submit(job("b"), 100_000)
    later = iter([True])  # hours later, one more transient OOM
    events = _run_with_load_ooms(p, lambda r: not r and next(later, False), now=100_000)
    assert [e.fields["job"] for e in events if e.ev is Ev.JOB_DONE] == ["b"]


def test_a_load_that_succeeds_forgets_the_room_it_needed_before() -> None:
    p = planner(budget=PROFILES.context_bytes + 320)  # room for three models
    loads: list[int] = []  # models resident at each load of formula
    once = iter([True])

    def fails(resident: set[ModelKey]) -> bool:
        loads.append(len(resident))
        return len(resident) == 2 and next(once, False)

    p.submit(job("a"), 0)
    _run_with_load_ooms(p, fails)  # beside two models: out of memory, then loaded with less
    p.submit(job("b"), 100_000)
    _run_with_load_ooms(p, fails, now=100_000)
    assert loads[0] == 2 and loads[1] < 2
    assert loads[2] == 2  # the floor went with the successful load: no eviction for it


def test_work_a_worker_cannot_load_waits_for_another_that_can() -> None:
    p = planner(budget=PROFILES.context_bytes + 150, workers=2)  # one model at a time
    for i in range(30):
        p.submit(job(f"j{i}"), i)
    events = _run_with_load_ooms(p, lambda resident: True, worker=W0)
    assert [e for e in events if e.ev is Ev.JOB_FAILED] == []
    assert len([e for e in events if e.ev is Ev.JOB_DONE]) == 30


@pytest.mark.parametrize("workers", [1, 2])
def test_with_every_model_resident_a_load_oom_is_tried_once_more(workers: int) -> None:
    # B0 never evicts, so a load can never get more room than it had: one more try as is
    p = planner("B0", workers=workers)
    for i in range(3):
        p.submit(job(f"j{i}"), i)
    once = iter([True])  # text_rec loads last, beside the others
    events = _run_with_load_ooms(
        p, lambda resident: next(once, False), worker=W0, kind=TaskKind.TEXT_REC
    )
    assert [e.fields["size"] for e in events if e.ev is Ev.OOM] == [0]
    assert [e for e in events if e.ev is Ev.JOB_FAILED] == []
    assert len([e for e in events if e.ev is Ev.JOB_DONE]) == 3


def test_with_every_model_resident_more_room_later_earns_another_try() -> None:
    # under B0 the most room grows only when models of kinds moved away are evicted; set
    # the residency directly to get there without a whole placement story
    p = planner("B0")
    worker = p._workers[W0]
    model = USE[TaskKind.TEXT_REC]

    def load_oom() -> bool:
        worker.running = Load(W0, model)
        p.on_result(LoadOom(W0, model), 0)
        return p._fits(worker, model)

    worker.resident = {USE[TaskKind.FORMULA]: 100, USE[TaskKind.TABLE]: 100}
    assert load_oom() and not load_oom()  # once more, then not at this room
    worker.resident = {}  # more room
    assert p._fits(worker, model)
    assert load_oom() and not load_oom()  # once more at the new most room, then not


@pytest.mark.parametrize("residency", ["all", "lookahead"])
def test_an_input_that_never_fits_fails_after_two_ooms_with_the_most_room(residency: str) -> None:
    # with residency "all" the most room is what is free, not what an empty worker would have
    policies = make_policies(PROFILES, **{**BASELINES["P"], "residency": residency})
    worker = WorkerSpec(W0, PROFILES.context_bytes + 2000, PROFILES.context_bytes)
    p = Planner(PPStructureV3(), PROFILES, USE, [worker], policies)
    p.submit(job("a"), 0)
    ooms = now = 0
    while not p.idle:
        now += 10
        commands = p.step(now)
        assert commands, "the planner stalled"
        for cmd in commands:
            if isinstance(cmd, Run) and cmd.model.kind is TaskKind.FORMULA:
                ooms += 1
                p.on_result(RunOom(cmd.worker, cmd.model, cmd.tasks[:1]), now)
                continue
            p.on_result(execute(cmd), now)
        complete_ready(p, now)
    events = p.take_events()
    assert [e.fields["job"] for e in events if e.ev is Ev.JOB_FAILED] == ["a"]
    rooms = [e.fields["room_bytes"] for e in events if e.ev is Ev.OOM]
    assert len(rooms) == ooms < MAX_INPUT_OOMS
    assert rooms.count(max(rooms)) == 2  # twice with the most room, then the job fails


def test_a_backlog_of_work_that_cannot_run_fails_without_deep_recursion() -> None:
    p = planner(budget=PROFILES.context_bytes + 150, workers=2)  # one model at a time
    for i in range(1500):
        p.submit(job(f"j{i}"), i)
    now = 0
    while now < 3_000_000:  # w1 holds a formula batch while formula work piles up
        now += 10
        commands = p.step(now)
        if not commands:
            break
        for cmd in commands:
            if cmd.worker == W0 and isinstance(cmd, Load) and cmd.model.kind is TaskKind.FORMULA:
                p.on_result(LoadOom(cmd.worker, cmd.model), now)
            elif not (cmd.worker == W1 and isinstance(cmd, Run)
                      and cmd.model.kind is TaskKind.FORMULA):  # fmt: skip
                p.on_result(execute(cmd), now)
        complete_ready(p, now)
    p.on_result(WorkerDied(W1, "gone"), now + 1)  # and stays down
    for t in range(now + 2, now + 22):
        for cmd in p.step(t):
            p.on_result(execute(cmd), t)
    failed = [e for e in p.take_events() if e.ev is Ev.JOB_FAILED]
    assert len(failed) > 1000  # every job with a formula, by w0 alone


def test_a_restarted_worker_may_load_a_model_that_did_not_load_before() -> None:
    p = planner()
    p.submit(job("a"), 0)
    _run_with_load_ooms(p, lambda resident: True)  # formula never loads: "a" fails
    p.on_result(WorkerDied(W0, "test"), 100_000)
    p.worker_restarted(W0, 100_001)
    p.submit(job("b"), 100_002)
    events = _run_with_load_ooms(p, lambda resident: False, now=100_002)
    assert [e.fields["job"] for e in events if e.ev is Ev.JOB_DONE] == ["b"]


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


@pytest.mark.parametrize("baseline", ["B1", "P"])
def test_the_pages_of_a_job_finish_in_page_order(baseline: str) -> None:
    p = planner(baseline, budget=10_000)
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
    p.extend_page(page.page.page_id, [request])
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
        p.extend_page(page_id, [TaskRequest(TaskKind.TEXT_REC, (0, 0, 1, 1))])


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


@pytest.mark.parametrize("batch", ["fixed", "memory"])
def test_an_input_that_failed_alone_joins_no_batch(batch: str) -> None:
    # a failure of its batch would teach the model's cap and scale, not the input's floor (§3.5)
    policies = make_policies(PROFILES, **{**BASELINES["P"], "batch": batch})
    p = Planner(PPStructureV3(), PROFILES, USE, [WorkerSpec(W0, 1000, 50)], policies)
    p.submit(job("a", arrival_ns=5, size=10), 5)
    [load] = p.step(5)
    p.on_result(execute(load), 6)
    [run] = p.step(6)
    assert isinstance(run, Run) and run.model.kind is TaskKind.LAYOUT
    p.on_result(RunOom(run.worker, run.model, run.tasks), 7)
    for name, arrival in (("b", 0), ("c", 1), ("d", 8)):  # due before and after a
        p.submit(job(name, arrival_ns=arrival, size=10), 8)
    layouts = [c for c in drive(p) if isinstance(c, Run) and c.model.kind is TaskKind.LAYOUT]
    assert [[t.job_id for t in c.tasks] for c in layouts] == [["b", "c", "d"], ["a"]]


def test_edf_lets_a_short_job_pass_a_long_one() -> None:
    p = planner("P")
    p.submit(job("long", pages=6, arrival_ns=0, size=10), 0)
    p.submit(job("short", pages=1, arrival_ns=1, size=10), 1)
    drive(p)
    done = [e.fields["job"] for e in p.take_events() if e.ev is Ev.JOB_DONE]
    assert done == ["short", "long"]


AUTOREGRESSIVE = (TaskKind.FORMULA, TaskKind.TABLE)
DECODER_PROFILES = ProfileSet(
    "test", 50, [profile(k, "m", max_batch=4, autoregressive=k in AUTOREGRESSIVE) for k in TaskKind]
)


def run_with_a_death(placement: str, workers: int, victim: str) -> tuple[Planner, list[Event]]:
    """Three 3-page jobs; ``victim`` dies on its first formula or table batch."""
    profiles = DECODER_PROFILES
    switches = {**BASELINES["P"], "placement": placement}
    specs = [WorkerSpec(WorkerId(f"w{i}"), 1000, profiles.context_bytes) for i in range(workers)]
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
                         [("fixed", 2, "w0"), ("shared", 2, "w0"), ("fixed", 3, "w0")])  # fmt: skip
def test_a_dead_worker_s_kinds_move_to_a_live_one_and_every_job_finishes(
    placement: str, workers: int, victim: str
) -> None:
    p, events = run_with_a_death(placement, workers, victim)
    assert p.idle
    assert sum(e.ev is Ev.JOB_DONE for e in events) == 3  # the crashed batch ran again, once


def test_a_command_that_never_reached_its_worker_does_not_make_its_tasks_suspects() -> None:
    # the pool found the process gone when it sent the command: nothing of it ran, so a
    # later real crash is the tasks' first, not their second
    p = planner("P", workers=2)
    p.submit(job("j", pages=1, size=10), 0)
    deaths = 0
    for now in range(1, 400):
        for cmd in p.step(now):
            if isinstance(cmd, Run) and deaths < 2:
                deaths += 1
                p.on_result(WorkerDied(cmd.worker, "gone", sent=deaths == 2), now)
                p.worker_restarted(cmd.worker, now)
            else:
                p.on_result(execute(cmd), now)
        complete_ready(p, now)
        if p.idle:
            break
    events = p.take_events()
    assert deaths == 2
    assert [e.fields["job"] for e in events if e.ev is Ev.JOB_DONE] == ["j"]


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
    specs = [WorkerSpec(WorkerId(f"w{i}"), 1000, DECODER_PROFILES.context_bytes) for i in range(2)]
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


def test_a_job_failed_while_its_batch_runs_drops_the_results() -> None:
    p = planner("P")
    p.submit(job("a", pages=1, size=10), 0)
    p.submit(job("b", pages=1, size=10), 0)
    run = None
    for _ in range(10):  # until the first layout batch is sent
        for cmd in p.step(0):
            if isinstance(cmd, Run):
                run = cmd
                break
            p.on_result(execute(cmd), 0)
        if run is not None:
            break
    assert run is not None
    failing = run.tasks[0].job_id
    p.fail_job(failing, "cancelled", 1)
    p.on_result(execute(run), 2)
    drive(p)
    events = p.take_events()
    done = {e.fields["job"] for e in events if e.ev is Ev.JOB_DONE}
    failed = {e.fields["job"] for e in events if e.ev is Ev.JOB_FAILED}
    assert failed == {failing} and done == {"a", "b"} - {failing}


def test_a_command_the_node_did_not_send_frees_its_worker() -> None:
    p = planner()
    with pytest.raises(ValueError):
        p.command_dropped(WorkerId("w0"))  # it runs nothing yet
    p.submit(job("j1"), 0)
    p.submit(job("j2"), 0)
    while not isinstance(cmd := p.step(0)[0], Run):
        p.on_result(execute(cmd), 0)
    for job_id in {t.job_id for t in cmd.tasks}:  # every job in it fails: nothing to send
        p.fail_job(job_id, "cannot read the page", 1)
    p.command_dropped(cmd.worker)
    p.submit(job("j3"), 2)
    assert p.step(2), "the worker takes the next work"


@pytest.mark.parametrize("box", [(-1, 0, 5, 5), (0, 0, 10**6, 5), (5, 5, 5, 9)])
def test_assembly_may_only_ask_for_boxes_inside_the_page(box: tuple[int, int, int, int]) -> None:
    p = planner()
    p.submit(job("a"), 0)
    now, ready = 0, list[PageOutputs]()
    while not ready:
        now += 10
        for cmd in p.step(now):
            p.on_result(execute(cmd), now)
        ready = p.take_ready()
    with pytest.raises(ValueError, match="bad task request"):
        p.extend_page(ready[0].page.page_id, [TaskRequest(TaskKind.TEXT_REC, box)])


def test_a_model_that_cannot_load_anywhere_does_not_evict_the_others_first() -> None:
    p = planner()  # one worker, room for every model
    evicted: list[int] = []
    now = 0
    for i in range(3):  # one job after another
        evicted.append(0)
        p.submit(job(f"j{i}"), now)
        while not p.idle:
            now += 10
            for cmd in p.step(now):
                if isinstance(cmd, Load) and cmd.model.kind is TaskKind.FORMULA:
                    p.on_result(LoadOom(cmd.worker, cmd.model), now)
                    continue
                evicted[-1] += isinstance(cmd, Evict)
                p.on_result(execute(cmd), now)
            complete_ready(p, now)
    failed = [e.fields["job"] for e in p.take_events() if e.ev is Ev.JOB_FAILED]
    assert failed == ["j0", "j1", "j2"]
    # j0 evicts to learn the model fails to load even alone; then no more room is made for it
    assert evicted[0] > 0 and evicted[1:] == [0, 0]


@pytest.mark.parametrize("overhead", [-1, 1000, 2000])
def test_a_worker_s_overhead_must_fit_its_budget(overhead: int) -> None:
    with pytest.raises(ConfigError):
        WorkerSpec(W0, 1000, overhead)


def test_a_late_oom_of_a_failed_job_does_not_fail_its_resubmission() -> None:
    from planner_support import execute as run_command
    from planner_support import planner as make_planner

    p = make_planner("B1")
    p.submit(job("a"), 0)
    now = 0
    while True:
        now += 10
        [cmd] = p.step(now)
        if isinstance(cmd, Run):
            break
        p.on_result(run_command(cmd), now)
    p.fail_job(cmd.tasks[0].job_id, "unreadable page", now)
    p.submit(job("a"), now + 1)  # the client sends the same id again
    p.take_events()
    p.on_result(RunOom(cmd.worker, cmd.model, cmd.tasks), now + 2)  # the old run's result
    assert not [e for e in p.take_events() if e.ev is Ev.JOB_FAILED]


def test_a_model_s_next_use_is_its_queue_head_or_its_parents_work() -> None:
    p = planner("P", budget=10_000)
    p.submit(job("late", arrival_ns=50), 50)
    p.submit(job("early", arrival_ns=0), 60)
    layout, text_det = USE[TaskKind.LAYOUT], USE[TaskKind.TEXT_DET]
    head = p._next_use(layout)
    assert head is not None and head == p._book.head_key(TaskKind.LAYOUT)
    assert p._next_use(text_det) is None  # nothing queued, nothing known to create it
    p._stats.record_children(TaskKind.LAYOUT, [TaskKind.TEXT_DET])
    assert p._next_use(text_det) == head  # after the layout work that creates it
    # running layout tasks count too
    now, runs = 100, list[Run]()
    while not runs:
        commands = p.step(now)
        runs = [c for c in commands if isinstance(c, Run)]
        for c in commands:
            if not isinstance(c, Run):
                p.on_result(execute(c), now)
        now += 10
    [run] = runs
    running = min(p._book.order_key(t) for t in run.tasks)  # the early job's page
    queued = p._book.head_key(TaskKind.LAYOUT)  # the late job's page
    assert run.model == layout and queued is not None and running < queued
    assert p._next_use(text_det) == running


def test_a_batch_oom_is_judged_against_the_most_room_the_model_can_have(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from schedocr.planner.policies import RecoverOom

    seen: list[tuple[int, int]] = []
    batch_failed = RecoverOom.batch_failed

    def spy(self: RecoverOom, model: ModelKey, tasks: object, room: int, most_room: int) -> None:
        seen.append((room, most_room))
        batch_failed(self, model, tasks, room, most_room)  # type: ignore[arg-type]

    monkeypatch.setattr(RecoverOom, "batch_failed", spy)
    p = planner("P", budget=10_000)
    p.submit(job("first"), 0)
    drive(p)  # every model loaded once: some stay resident
    p.submit(job("a", pages=4), 0)
    now = 10_000
    while not seen:
        now += 10
        for c in p.step(now):
            p.on_result(execute(c, oom=lambda run: len(run.tasks) > 1), now)
    worker = p._workers[WorkerId("w0")]
    [(room, most_room)] = seen
    assert most_room == worker.room_with_only(PROFILES[USE[TaskKind.LAYOUT]].weights_bytes)
    assert room < most_room  # other models held the rest: no ceiling from this OOM
    assert USE[TaskKind.LAYOUT] not in p._policies.oom.ceilings  # type: ignore[attr-defined]


def test_the_workers_of_a_node_share_one_budget() -> None:
    # an input's OOM floor is learned against the most room of the worker it failed on
    specs = [
        WorkerSpec(WorkerId("w0"), 1000, PROFILES.context_bytes),
        WorkerSpec(WorkerId("w1"), 2000, PROFILES.context_bytes),
    ]
    policies = make_policies(PROFILES, **BASELINES["P"])
    with pytest.raises(ConfigError, match="one budget"):
        Planner(PPStructureV3(), PROFILES, USE, specs, policies)


def _first_run(p: Planner, now: int = 0) -> Run:
    while True:
        for cmd in p.step(now):
            if isinstance(cmd, Run):
                return cmd
            p.on_result(execute(cmd), now)


def test_tasks_that_were_running_when_a_worker_died_never_join_another_batch() -> None:
    # a suspect runs alone even when it is not the head: an urgent job arrives after the
    # crash and leads the layout queue, with the suspects right behind it
    p = planner("P")
    p.submit(job("big", pages=8, arrival_ns=0, size=10), 0)
    crashed = _first_run(p)
    suspects = {t.task_id for t in crashed.tasks}
    assert len(suspects) > 1
    p.on_result(WorkerDied(crashed.worker, "crash"), 1)
    p.worker_restarted(crashed.worker, 1)
    p.submit(job("urgent", pages=1, arrival_ns=2, size=10), 2)
    runs = [c for c in drive(p) if isinstance(c, Run)]
    with_suspects = [r for r in runs if suspects & {t.task_id for t in r.tasks}]
    assert with_suspects and all(len(r.tasks) == 1 for r in with_suspects)


def test_a_worker_evicts_the_models_of_kinds_given_back_to_their_worker() -> None:
    switches = {**BASELINES["B1"], "placement": "fixed"}
    specs = [WorkerSpec(WorkerId(f"w{i}"), 1000, DECODER_PROFILES.context_bytes) for i in range(2)]
    p = Planner(
        PPStructureV3(), DECODER_PROFILES, USE, specs, make_policies(DECODER_PROFILES, **switches)
    )
    p.on_result(WorkerDied(W0, "crash"), 0)  # w1 runs every kind meanwhile
    p.submit(job("a"), 0)
    loaded_on_w1: set[ModelKey] = set()
    now = 0
    while not (loaded_on_w1 & {USE[k] for k in AUTOREGRESSIVE}):
        now += 1
        for cmd in p.step(now):
            if isinstance(cmd, Load) and cmd.worker == W1:
                loaded_on_w1.add(cmd.model)
            p.on_result(execute(cmd), now)
        complete_ready(p, now)
    p.worker_restarted(W0, now + 1)  # takes the decoders back
    commands = p.step(now + 1)
    evicted = {c.model for c in commands if isinstance(c, Evict) and c.worker == W1}
    assert evicted and all(m.kind in AUTOREGRESSIVE for m in evicted)


def test_a_run_counts_as_a_use_for_lru() -> None:
    p = planner("B1")
    p.submit(job("a"), 0)
    [load] = p.step(1)
    p.on_result(execute(load), 1)  # loaded at 1
    [run] = p.step(5)
    assert isinstance(run, Run) and p._workers[run.worker].last_used_ns[run.model] == 5


def test_no_crashed_task_is_remembered_once_its_page_is_done() -> None:
    p, _ = run_with_a_death("shared", 2, "w0")
    assert p.idle and not p._crashed


def test_times_are_counted_from_a_job_s_arrival_and_judged_by_its_deadline() -> None:
    # two one-page jobs that arrive at 5 s: due at 20 s
    p = planner()
    for name in ("on-time", "late"):
        p.submit(job(name, arrival_ns=5 * S), 5 * S)
    ready: list[PageOutputs] = []
    now = 5 * S
    while len(ready) < 2:
        now += 10
        for cmd in p.step(now):
            p.on_result(execute(cmd), now)
        ready += p.take_ready()
    by_job = {str(page.page.job_id): page.page.page_id for page in ready}
    p.complete_page(by_job["on-time"], 20 * S)
    p.complete_page(by_job["late"], 20 * S + 1)
    events = p.take_events()
    pages = {e.fields["job"]: e.fields["latency_ns"] for e in events if e.ev is Ev.PAGE_DONE}
    assert pages == {"on-time": 15 * S, "late": 15 * S + 1}
    jobs = {e.fields["job"]: e.fields for e in events if e.ev is Ev.JOB_DONE}
    assert jobs["on-time"]["latency_ns"] == 15 * S and jobs["on-time"]["on_time"] is True
    assert jobs["late"]["latency_ns"] == 15 * S + 1 and jobs["late"]["on_time"] is False


def decoder_planner(placement: str, workers: int = 2, budget: int = 1000) -> Planner:
    profiles = DECODER_PROFILES
    switches = {**BASELINES["P"], "placement": placement}
    specs = [WorkerSpec(WorkerId(f"w{i}"), budget, profiles.context_bytes) for i in range(workers)]
    return Planner(PPStructureV3(), profiles, USE, specs, make_policies(profiles, **switches))


def test_a_worker_is_sent_only_the_kinds_it_was_given() -> None:
    p = decoder_planner("fixed")
    for i in range(6):
        p.submit(job(f"j{i}", pages=2), 0)
    given = {W0: set(AUTOREGRESSIVE), W1: set(TaskKind) - set(AUTOREGRESSIVE)}
    sent: dict[WorkerId, set[TaskKind]] = {W0: set(), W1: set()}
    for cmd in drive(p):
        if not isinstance(cmd, Evict):
            sent[cmd.worker].add(cmd.model.kind)
    assert sent == given


def test_work_its_only_worker_cannot_load_fails_instead_of_waiting() -> None:
    # the other worker is alive, but does not run that kind: nobody will ever take it
    p = decoder_planner("fixed", budget=DECODER_PROFILES.context_bytes + 150)
    p.submit(job("a"), 0)
    events = _run_with_load_ooms(p, lambda resident: True)
    [failed] = [e for e in events if e.ev is Ev.JOB_FAILED]
    assert "does not fit" in failed.fields["reason"]


@pytest.mark.parametrize(("later_ns", "first"), [(900, "b"), (1100, "a")])
def test_the_planner_weighs_a_load_against_the_deadlines(later_ns: int, first: str) -> None:
    """Layout is resident. Job a's text detection is due first, and its model must load
    (1000 ns); job b's layout is due ``later_ns`` after it."""
    p = planner("P", budget=10_000)
    p.submit(job("a"), 0)
    now = 0
    while p._book.head_key(TaskKind.TEXT_DET) is None:  # a's layout and what it finds
        now += 1
        for cmd in p.step(now):
            assert cmd.model.kind is TaskKind.LAYOUT or not isinstance(cmd, Run)
            p.on_result(execute(cmd), now)
    p.submit(job("b", arrival_ns=later_ns), now)
    [cmd] = p.step(now + 1)
    if first == "b":
        assert isinstance(cmd, Run) and cmd.model.kind is TaskKind.LAYOUT
        assert {t.job_id for t in cmd.tasks} == {"b"}
    else:
        assert isinstance(cmd, Load) and cmd.model.kind is not TaskKind.LAYOUT


def test_running_work_of_a_failed_job_says_nothing_of_a_model_s_next_use() -> None:
    p = planner("P", budget=10_000)
    p.submit(job("a"), 0)
    now, running = 0, False
    while not running:
        now += 10
        for cmd in p.step(now):
            if isinstance(cmd, Run):
                running = True  # its reply is still to come
            else:
                p.on_result(execute(cmd), now)
    p._stats.record_children(TaskKind.LAYOUT, [TaskKind.TEXT_DET])
    assert p._next_use(USE[TaskKind.TEXT_DET]) is not None
    p.fail_job(job("a").job_id, "unreadable", now)
    assert p._next_use(USE[TaskKind.TEXT_DET]) is None

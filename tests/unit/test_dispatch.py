"""Phase 2 dispatcher and routing (02-architecture §2.6)."""

from __future__ import annotations

from helpers import job
from schedocr.core.events import Ev
from schedocr.core.report import JobReport, NodeReport, WorkerReport
from schedocr.dispatch.dispatcher import Dispatcher
from schedocr.dispatch.routing import Candidate, LeastLoaded, RoundRobin, StateAware

S = 1_000_000_000
WORKER = WorkerReport("w0", True, ("layout",), ("layout/m",), 10**9)


def report(node: str, jobs: tuple[JobReport, ...] = (), page_s: float | None = 1.0,
           workers: int = 1, cold_s: float = 0) -> NodeReport:  # fmt: skip
    return NodeReport(node, 0, (WORKER,) * workers, jobs,
                      None if page_s is None else page_s * S, 0.0, int(cold_s * S))  # fmt: skip


def busy(pages: int, deadline_s: float) -> tuple[JobReport, ...]:
    return (JobReport("old", int(deadline_s * S), pages),)


def test_round_robin_and_least_loaded() -> None:
    nodes = [Candidate(report("b", busy(5, 100))), Candidate(report("a", busy(9, 100)))]
    rr = RoundRobin()
    assert [rr.choose(job(), nodes) for _ in range(3)] == ["a", "b", "a"]
    assert LeastLoaded().choose(job(), nodes) == "b"


def test_state_aware_looks_at_work_due_first_speed_and_cold_models() -> None:
    new = job("new", pages=2, arrival_ns=0)  # due at 20 s
    # more pages in total on a, but due after the new job: they do not delay it
    a = Candidate(report("a", busy(30, 500)))
    b = Candidate(report("b", busy(5, 10)))
    assert StateAware().choose(new, [a, b]) == "a"
    assert LeastLoaded().choose(new, [a, b]) == "b"
    # two workers halve the work; a cold node pays its loads
    assert StateAware().choose(new, [Candidate(report("a", busy(8, 10), workers=2)), b]) == "a"
    assert StateAware().choose(new, [Candidate(report("a", cold_s=9)), b]) == "b"
    # nothing measured anywhere: least loaded
    unmeasured = [Candidate(report(n, busy(p, 10), page_s=None)) for n, p in (("a", 3), ("b", 1))]
    assert StateAware().choose(new, unmeasured) == "b"


def test_jobs_wait_for_a_node_and_count_against_it_until_reported() -> None:
    d = Dispatcher(LeastLoaded(), ["a", "b"])
    d.submit(job("j1", pages=4), 0)
    assert d.step(0) == [] and d.held == 1  # no node has reported yet
    d.on_report(report("a"), 1)
    d.on_report(report("b"), 1)
    d.submit(job("j2", pages=1), 2)
    routes = d.step(2)
    # j1 went to a; a now holds 4 unreported pages, so j2 goes to b
    assert [(r.job.job_id, r.node) for r in routes] == [("j1", "a"), ("j2", "b")]


def test_a_silent_node_is_down_and_its_unfinished_jobs_move() -> None:
    d = Dispatcher(RoundRobin(), ["a", "b"], down_after_ns=3 * S)
    d.on_report(report("a"), 0)
    d.on_report(report("b"), 0)
    for i in range(4):
        d.submit(job(f"j{i}"), 0)
    first = {r.job.job_id: r.node for r in d.step(0)}
    on_a = sorted(j for j, n in first.items() if n == "a")
    d.on_job_end(on_a[0], S)  # one of a's jobs finished before a went silent
    d.on_report(report("b"), 3 * S)
    moved = d.step(4 * S)  # a last reported at 0
    assert [(r.job.job_id, r.node) for r in moved] == [(on_a[1], "b")]
    events = [e.ev for e in d.take_events()]
    assert events.count(Ev.NODE_UP) == 2 and Ev.NODE_DOWN in events
    d.on_report(report("a"), 5 * S)  # back up
    assert Ev.NODE_UP in [e.ev for e in d.take_events()]


def holding(node: str, *jobs: str) -> NodeReport:
    return report(node, tuple(JobReport(j, 100 * S, 1) for j in jobs))


def test_a_node_back_from_down_keeps_its_jobs_instead_of_getting_them_twice() -> None:
    d = Dispatcher(RoundRobin(), ["a"], down_after_ns=3 * S)
    d.on_report(report("a"), 0)
    d.submit(job("j1"), 0)
    assert [r.node for r in d.step(0)] == ["a"]
    assert d.step(4 * S) == [] and d.held == 1  # a went silent: j1 waits for a node
    d.on_report(holding("a", "j1"), 5 * S)  # a is back, and still has j1
    assert d.step(5 * S) == [] and d.held == 0


def test_a_restarted_dispatcher_rebuilds_from_its_log_and_the_reports() -> None:
    d = Dispatcher(RoundRobin(), ["a", "b"])
    for j in ("done", "on_a", "nowhere"):
        d.submit(job(j), 0)
    d.restore_ended(["done"])  # from its own log
    d.on_report(holding("a", "on_a"), 1)
    d.on_report(report("b"), 1)
    routes = d.step(1)
    assert [r.job.job_id for r in routes] == ["nowhere"]  # lost with the old dispatcher
    assert not d.all_ended(["done", "on_a"])
    assert d.on_job_end("on_a", 2) and d.all_ended(["done", "on_a"])


def test_reported_deadlines_are_moved_to_the_dispatcher_clock() -> None:
    d = Dispatcher(LeastLoaded(), ["a"])
    # the node's clock started 50 s before ours: its 60 s is our 10 s
    shown = NodeReport("a", 70 * S, (WORKER,), (JobReport("old", 60 * S, 3),), S, 0.0, 0)
    d.on_report(shown, 20 * S)
    d.submit(job("new"), 20 * S)
    [route] = d.step(20 * S)
    assert route.node == "a"
    candidate = d._candidate(d._nodes["a"])
    assert candidate.report.jobs[0].deadline_ns == 10 * S

"""The dispatcher: holds nodes' reports and the jobs routed to them, routes new jobs and
re-routes the jobs of a node that stops reporting (02-architecture §2.6).

What a node reports holding is the truth about where a job is: a job a node reports is never
routed again, whether the dispatcher routed it there, lost track of it (the node came back
after it was thought down) or forgot it (the dispatcher restarted)."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from typing import Any

from schedocr.core.events import Ev, Event
from schedocr.core.jobs import Job
from schedocr.core.report import JobReport, NodeReport
from schedocr.dispatch.routing import Candidate, Router

DOWN_AFTER_NS = 3_000_000_000  # a node silent this long is down


@dataclass(frozen=True, slots=True)
class Route:
    job: Job
    node: str


@dataclass(slots=True)
class _Node:
    name: str
    report: NodeReport | None = None
    seen_ns: int = 0  # dispatcher clock at the last report
    up: bool = False  # up once it has reported
    jobs: dict[str, Job] = field(default_factory=dict)  # routed here and not ended


class Dispatcher:
    def __init__(self, router: Router, nodes: Iterable[str], down_after_ns: int = DOWN_AFTER_NS):
        self._router = router
        self._nodes = {n: _Node(n) for n in nodes}
        if not self._nodes:
            raise ValueError("a dispatcher needs at least one node")
        self._down_after_ns = down_after_ns
        self._held: list[Job] = []  # waiting for a node that is up
        self._known: dict[str, Job] = {}  # every job submitted
        self._ended: set[str] = set()
        self._events: list[Event] = []

    def submit(self, job: Job, now_ns: int) -> None:
        pages = len(job.pages)
        self._emit(Ev.JOB_ARRIVED, now_ns, job=job.job_id, pages=pages, deadline_ns=job.deadline_ns)
        self._known[str(job.job_id)] = job
        self._held.append(job)

    def restore_ended(self, job_ids: Iterable[str]) -> None:
        """Jobs that ended before a restart (from the dispatcher's own log)."""
        self._ended.update(job_ids)

    def on_report(self, report: NodeReport, now_ns: int) -> None:
        node = self._nodes[report.node]
        if not node.up:
            self._emit(Ev.NODE_UP, now_ns, node=node.name)
        # deadlines in a report are on the node's clock; routing compares them with deadlines
        # on ours, so move them by the difference (the report's transit time is ignored)
        shift = now_ns - report.ts_ns
        jobs = tuple(replace(j, deadline_ns=j.deadline_ns + shift) for j in report.jobs)
        report = replace(report, jobs=jobs)
        node.report, node.seen_ns, node.up = report, now_ns, True
        for held in report.jobs:
            job = self._known.get(held.job)
            if job is None or held.job in self._ended:
                continue
            if any(held.job in n.jobs for n in self._nodes.values()):
                continue  # routed and held (maybe twice, after a re-route): the first end wins
            node.jobs[held.job] = job
            self._held = [j for j in self._held if str(j.job_id) != held.job]

    def on_job_end(self, job_id: str, now_ns: int) -> bool:
        """A node finished, failed or rejected the job; only the first end counts (a job
        re-routed from a node thought down may end twice). True: this is the first."""
        if job_id in self._ended:
            return False
        self._ended.add(job_id)
        for node in self._nodes.values():
            node.jobs.pop(job_id, None)
        return True

    def all_ended(self, job_ids: Iterable[str]) -> bool:
        return all(j in self._ended for j in job_ids)

    @property
    def up(self) -> list[str]:
        return [n.name for n in self._nodes.values() if n.up]

    def step(self, now_ns: int) -> list[Route]:
        """Mark silent nodes down, then route held jobs (re-routed ones first)."""
        for node in self._nodes.values():
            if node.up and now_ns - node.seen_ns > self._down_after_ns:
                node.up = False
                orphans = [j for j in node.jobs.values() if j.job_id not in self._ended]
                node.jobs.clear()
                self._emit(Ev.NODE_DOWN, now_ns, node=node.name, jobs=len(orphans))
                self._held[:0] = sorted(orphans, key=lambda j: j.deadline_ns)
        routes = []
        while self._held and (live := [n for n in self._nodes.values() if n.up]):
            job = self._held.pop(0)
            if job.job_id in self._ended:
                continue
            target = self._nodes[self._router.choose(job, [self._candidate(n) for n in live])]
            target.jobs[str(job.job_id)] = job
            self._emit(Ev.JOB_ROUTED, now_ns, job=job.job_id, node=target.name)
            routes.append(Route(job, target.name))
        return routes

    def take_events(self) -> list[Event]:
        events, self._events = self._events, []
        return events

    @property
    def held(self) -> int:
        return len(self._held)

    def _candidate(self, node: _Node) -> Candidate:
        assert node.report is not None
        shown = {j.job for j in node.report.jobs}
        routed = tuple(
            JobReport(str(j.job_id), j.deadline_ns, len(j.pages))
            for j in node.jobs.values()
            if str(j.job_id) not in shown
        )
        return Candidate(node.report, routed)

    def _emit(self, ev: Ev, now_ns: int, **fields: Any) -> None:
        self._events.append(Event(ev, now_ns, fields))

"""An open-loop load generator: each job is sent when the trace says, whatever the server is doing;
then the client waits until every job has ended.

A run is not reported if the server stamped the arrivals too far from when they were due: over
``MAX_ARRIVAL_LAG_P95_MS`` at p95, or over ``MAX_ARRIVAL_LAG_MS`` for any job.
"""

from __future__ import annotations

import asyncio
import json
import mimetypes
import time
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from schedocr_bench import rundir
from schedocr_bench.metrics import percentile
from schedocr_bench.trace import Trace, TraceJob

MAX_ARRIVAL_LAG_P95_MS = 50.0
MAX_ARRIVAL_LAG_MS = 500.0  # any one job
POLL_S = 0.5
SLEEP_STEP_S = 0.05
TIMEOUT_S = 600.0
# With no job ending for this long the server is stuck; its own stall check allows 30 min.
SILENT_S = 7200.0


class ServerGoneError(RuntimeError):
    pass


class ServerStuckError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class Sent:
    job: str
    due_ns: int  # all three since the client's start
    sent_ns: int
    accepted_ns: int
    status: int
    error: str | None = None


@dataclass(frozen=True, slots=True)
class Played:
    start_ns: int  # time.monotonic_ns() at the client's start
    sends: list[Sent]


@dataclass(frozen=True, slots=True)
class ClientReport:
    jobs: int
    accepted: int
    send_lag_p95_ms: float  # the client's own lateness in sending
    arrival_lag_p95_ms: float  # the server's stamp against due, early or late
    arrival_lag_max_ms: float
    ok: bool

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def files_of(job: TraceJob, root: Path) -> list[tuple[str, tuple[str, bytes, str]]]:
    """The multipart parts of a job: one image file per page."""
    parts = []
    for page in job.pages:
        path = root / page.path
        if page.index or path.suffix.lower() == ".pdf":
            raise ValueError(f"{job.job}: the client sends page images, not PDF pages")
        mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        parts.append(("file", (path.name, path.read_bytes(), mime)))
    return parts


async def play(
    trace: Trace, root: Path, base_url: str, alive: Callable[[], bool] = lambda: True
) -> Played:
    """Send every job on time and return once all have ended. Raises ``ServerGoneError`` if
    ``alive`` turns false, ``ServerStuckError`` if no job ends for SILENT_S."""
    import httpx  # of the bench extra, which reports do without

    bodies = {j.job: files_of(j, root) for j in trace.jobs}  # read before the clock starts
    limits = httpx.Limits(max_connections=None, max_keepalive_connections=None)
    async with httpx.AsyncClient(base_url=base_url, timeout=TIMEOUT_S, limits=limits) as http:
        # opens a connection and warms the server, or the first job would pay about 40 ms
        (await http.get("/jobs")).raise_for_status()
        start = time.monotonic_ns()

        async def send(job: TraceJob) -> Sent:
            await _until(start + job.at_ns)
            sent = time.monotonic_ns() - start
            try:
                r = await http.post("/jobs", params={"id": job.job}, files=bodies[job.job])
                error = None if r.status_code == 202 else r.text
                status = r.status_code
            except httpx.HTTPError as e:
                status, error = 0, repr(e)
            return Sent(job.job, job.at_ns, sent, time.monotonic_ns() - start, status, error)

        sends = list(await asyncio.gather(*(send(j) for j in trace.jobs)))
        accepted = sum(s.status == 202 for s in sends)
        ended, changed = -1, time.monotonic()
        while True:
            if not alive():
                raise ServerGoneError("the server exited during the run")
            try:
                counts = (await http.get("/jobs")).json()
            except httpx.HTTPError:
                counts = None  # alive() is asked again next round
            if counts is not None:
                if counts["done"] + counts["failed"] >= accepted:
                    return Played(start, sends)
                if counts["done"] + counts["failed"] != ended:
                    ended, changed = counts["done"] + counts["failed"], time.monotonic()
            if time.monotonic() - changed > SILENT_S:
                raise ServerStuckError(f"no job ended for {SILENT_S:.0f} s: the server is stuck")
            await asyncio.sleep(POLL_S)


async def _until(due_ns: int) -> None:
    """Sleep in short steps, about 1 ms late at the end. One long asyncio sleep is late by about
    1 ms per second of its length under WSL2."""
    while (left := due_ns - time.monotonic_ns()) > 0:
        await asyncio.sleep(min(left / 1e9, SLEEP_STEP_S))


def report(played: Played, arrivals: Mapping[str, int]) -> ClientReport:
    """``arrivals``: the server's stamp of each accepted job, on ``time.monotonic_ns``."""
    sends = played.sends
    send_lags = [(s.sent_ns - s.due_ns) / 1e6 for s in sends]
    lags = [
        abs(arrivals[s.job] - played.start_ns - s.due_ns) / 1e6 for s in sends if s.job in arrivals
    ]
    accepted = sum(s.status == 202 for s in sends)
    p95 = percentile(lags, 95) if lags else 0.0
    most = max(lags, default=0.0)
    return ClientReport(
        jobs=len(sends),
        accepted=accepted,
        send_lag_p95_ms=percentile(send_lags, 95) if send_lags else 0.0,
        arrival_lag_p95_ms=p95,
        arrival_lag_max_ms=most,
        ok=accepted == len(sends) == len(lags)
        and p95 <= MAX_ARRIVAL_LAG_P95_MS
        and most <= MAX_ARRIVAL_LAG_MS,
    )


def write(played: Played, arrivals: Mapping[str, int], out: Path) -> ClientReport:
    with (out / rundir.CLIENT_LOG).open("w", encoding="utf-8") as f:
        for s in played.sends:
            f.write(json.dumps(asdict(s)) + "\n")
    summary = report(played, arrivals)
    rundir.write(out, rundir.CLIENT, summary.as_dict())
    return summary

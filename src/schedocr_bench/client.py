"""An open-loop load generator: each trace job is sent when the trace says, whatever the
server is doing, then the client waits until every job has ended.

Every send is logged with when it was due, sent and accepted. What counts is when the
server stamped each job's arrival, against when it was due: that delay is added to every
latency the run measures (and pushes the deadline later). A run where it is large did not
offer the trace's load as the trace says and is not reported: most jobs late (p95 over
``MAX_ARRIVAL_LAG_P95_MS``), or any job very late (over ``MAX_ARRIVAL_LAG_MS``). With some
twenty jobs a run, a p99 is the slowest job: one hiccup of a few tens of ms (a GIL pause)
would throw a run away while its latencies, tens of seconds, barely change.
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

from schedocr_bench.metrics import percentile
from schedocr_bench.trace import Trace, TraceJob

CLIENT_FILE = "client.json"
MAX_ARRIVAL_LAG_P95_MS = 50.0
MAX_ARRIVAL_LAG_MS = 500.0  # any one job
POLL_S = 0.5
SLEEP_STEP_S = 0.05
TIMEOUT_S = 600.0
# no job ending for this long means the server is stuck (its own stall check allows 30 min
# without progress, and a long job may hold the last ones back for a while)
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
    # server stamp - due, early or late: how far the load offered was from the trace's
    arrival_lag_p95_ms: float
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
    """Send every job on time; return once all have ended on the server. Raises
    ``ServerGoneError`` if ``alive`` says the server is gone meanwhile, ``ServerStuckError``
    if no job ends for SILENT_S."""
    import httpx  # the bench extra; reports and MLflow logging do without it

    bodies = {j.job: files_of(j, root) for j in trace.jobs}  # read before the clock starts
    limits = httpx.Limits(max_connections=None, max_keepalive_connections=None)
    async with httpx.AsyncClient(base_url=base_url, timeout=TIMEOUT_S, limits=limits) as http:
        # a first request opens a connection and warms the server's request path; made
        # here, it is not charged to the first job (about 40 ms otherwise)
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
                counts = None  # checked again against alive() next round
            if counts is not None:
                if counts["done"] + counts["failed"] >= accepted:
                    return Played(start, sends)
                if counts["done"] + counts["failed"] != ended:
                    ended, changed = counts["done"] + counts["failed"], time.monotonic()
            if time.monotonic() - changed > SILENT_S:
                raise ServerStuckError(f"no job ended for {SILENT_S:.0f} s: the server is stuck")
            await asyncio.sleep(POLL_S)


async def _until(due_ns: int) -> None:
    """Sleep until ``due_ns`` (time.monotonic_ns) in short steps: one long asyncio sleep
    oversleeps in proportion to its length (about 1 ms per second measured under WSL2,
    100 ms on a 15-minute gap); short steps keep the lateness near 1 ms."""
    while (left := due_ns - time.monotonic_ns()) > 0:
        await asyncio.sleep(min(left / 1e9, SLEEP_STEP_S))


def report(played: Played, arrivals: Mapping[str, int]) -> ClientReport:
    """``arrivals``: each accepted job's arrival as the server stamped it, on
    ``time.monotonic_ns``."""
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
    """``client.jsonl`` (one line per send) and ``client.json`` (the summary)."""
    with (out / "client.jsonl").open("w", encoding="utf-8") as f:
        for s in played.sends:
            f.write(json.dumps(asdict(s)) + "\n")
    summary = report(played, arrivals)
    (out / CLIENT_FILE).write_text(json.dumps(summary.as_dict(), indent=2), encoding="utf-8")
    return summary

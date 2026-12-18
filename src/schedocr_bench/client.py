"""An open-loop load generator: each trace job is sent when the trace says, whatever the
server is doing, then the client waits until every job has ended.

Every send is logged with when it was due, sent and accepted. A run whose sends lagged
(p99 over ``MAX_SEND_LAG_MS``) did not offer the trace's load and is not reported.
"""

from __future__ import annotations

import asyncio
import json
import mimetypes
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from schedocr_bench.metrics import percentile
from schedocr_bench.trace import Trace, TraceJob

CLIENT_FILE = "client.json"
MAX_SEND_LAG_MS = 50.0
POLL_S = 0.5
TIMEOUT_S = 600.0


@dataclass(frozen=True, slots=True)
class Sent:
    job: str
    due_ns: int  # all three since the client's start
    sent_ns: int
    accepted_ns: int
    status: int
    error: str | None = None


@dataclass(frozen=True, slots=True)
class ClientReport:
    jobs: int
    accepted: int
    send_lag_p99_ms: float
    send_lag_max_ms: float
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


async def play(trace: Trace, root: Path, base_url: str) -> list[Sent]:
    """Send every job on time; return once all have ended on the server."""
    import httpx  # the bench extra; reports and MLflow logging do without it

    bodies = {j.job: files_of(j, root) for j in trace.jobs}  # read before the clock starts
    limits = httpx.Limits(max_connections=None, max_keepalive_connections=None)
    async with httpx.AsyncClient(base_url=base_url, timeout=TIMEOUT_S, limits=limits) as http:
        start = time.monotonic_ns()

        async def send(job: TraceJob) -> Sent:
            delay = start + job.at_ns - time.monotonic_ns()
            if delay > 0:
                await asyncio.sleep(delay / 1e9)
            sent = time.monotonic_ns() - start
            try:
                r = await http.post("/jobs", params={"id": job.job}, files=bodies[job.job])
                error = None if r.status_code == 202 else r.text
                status = r.status_code
            except httpx.HTTPError as e:
                status, error = 0, repr(e)
            return Sent(job.job, job.at_ns, sent, time.monotonic_ns() - start, status, error)

        sends = await asyncio.gather(*(send(j) for j in trace.jobs))
        accepted = sum(s.status == 202 for s in sends)
        while True:
            counts = (await http.get("/jobs")).json()
            if counts["done"] + counts["failed"] >= accepted:
                return list(sends)
            await asyncio.sleep(POLL_S)


def report(sends: list[Sent]) -> ClientReport:
    lags = [(s.sent_ns - s.due_ns) / 1e6 for s in sends]
    p99 = percentile(lags, 99) if lags else 0.0
    accepted = sum(s.status == 202 for s in sends)
    return ClientReport(
        jobs=len(sends),
        accepted=accepted,
        send_lag_p99_ms=p99,
        send_lag_max_ms=max(lags, default=0.0),
        ok=accepted == len(sends) and p99 <= MAX_SEND_LAG_MS,
    )


def write(sends: list[Sent], out: Path) -> ClientReport:
    """``client.jsonl`` (one line per send) and ``client.json`` (the summary)."""
    with (out / "client.jsonl").open("w", encoding="utf-8") as f:
        for s in sends:
            f.write(json.dumps(asdict(s)) + "\n")
    summary = report(sends)
    (out / CLIENT_FILE).write_text(json.dumps(summary.as_dict(), indent=2), encoding="utf-8")
    return summary

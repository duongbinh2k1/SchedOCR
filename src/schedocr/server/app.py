"""The HTTP API (02-architecture §2.2).

    POST   /jobs[?id=...]     multipart, one or more ``file`` parts (PDFs, images): a job of
                              their pages in order -> 202 {"job", "pages", "deadline_in_s"}
                              (400 bad id or files, 409 id taken, 411 no Content-Length,
                              413 too large: bytes, pages or pixels, 415 not a PDF or
                              image, 503 not taking jobs)
    GET    /jobs              how many jobs are queued, running, done, failed
    GET    /jobs/{id}         a job's state, latency, on time, seconds to its deadline
    GET    /jobs/{id}/result  its documents once done (409 not yet; 410 it failed)
    DELETE /jobs/{id}         forget an ended job and its documents (the server also keeps
                              only the last 10 000 ended jobs)
    GET    /ready             200 while the node takes jobs, else 503 (draining); while the
                              node warms up, connections wait
    GET    /info              what the node runs: workflow, models, policies, budget
    GET    /metrics           Prometheus metrics (server/metrics.py)

A job's arrival time is taken when its request comes in, before its body is read: upload
time counts against its deadline as it would for any client.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from schedocr.core.units import NS_PER_S, Clock
from schedocr.server.intake import Intake, RejectedError, Upload
from schedocr.server.jobs import JobStore, ShuttingDownError, State

FILE_FIELD = "file"
# Large documents: a few hundred page images.
MAX_FILES = 1000
MAX_UPLOAD_BYTES = 1 << 30


def make_app(
    intake: Intake,
    store: JobStore,
    clock: Clock,
    ready: Callable[[], bool],
    info: Mapping[str, Any],
    metrics: Callable[[], tuple[bytes, str]] | None = None,
) -> Starlette:
    async def submit(request: Request) -> Response:
        arrival_ns = clock()  # before anything is read
        job_id = request.query_params.get("id")
        try:
            if not ready():
                raise RejectedError(503, "not taking jobs")
            if _length(request) > MAX_UPLOAD_BYTES:
                raise RejectedError(413, f"a job is at most {MAX_UPLOAD_BYTES} bytes")
            intake.check_id(job_id)
        except RejectedError as e:
            return _error(e.status, str(e))
        form = await request.form(max_files=MAX_FILES)  # file parts spill to disk
        try:
            uploads = []
            for part in form.getlist(FILE_FIELD):
                if not isinstance(part, UploadFile):
                    return _error(400, f"{FILE_FIELD} parts must be files")
                uploads.append(Upload(part.filename or "", part.file))
            job = await run_in_threadpool(intake.accept, uploads, job_id, arrival_ns)
        except RejectedError as e:
            return _error(e.status, str(e))
        except ShuttingDownError as e:
            return _error(503, str(e))
        finally:
            await form.close()
        return JSONResponse(
            {
                "job": job.job_id,
                "pages": len(job.pages),
                "deadline_in_s": (job.deadline_ns - job.arrival_ns) / NS_PER_S,
            },
            status_code=202,
        )

    async def counts(request: Request) -> Response:
        return JSONResponse(store.counts())

    async def status(request: Request) -> Response:
        body = store.status(request.path_params["job"], clock())
        return _error(404, "no such job") if body is None else JSONResponse(body)

    async def result(request: Request) -> Response:
        found = store.result(request.path_params["job"], clock())
        if found is None:
            return _error(404, "no such job")
        state, body = found
        # not done yet: 409, try later; failed: 410, there will be no result
        code = {State.DONE: 200, State.FAILED: 410}.get(state, 409)
        return JSONResponse(body, status_code=code)

    async def forget(request: Request) -> Response:
        forgotten = store.forget(request.path_params["job"])
        if forgotten is None:
            return _error(404, "no such job")
        if not forgotten:
            return _error(409, "the job has not ended")
        return Response(status_code=204)

    async def is_ready(request: Request) -> Response:
        ok = ready()
        return JSONResponse({"ready": ok}, status_code=200 if ok else 503)

    async def describe(request: Request) -> Response:
        return JSONResponse(dict(info))

    async def prometheus(request: Request) -> Response:
        if metrics is None:
            return _error(404, "metrics are off")
        body, content_type = metrics()
        return Response(body, media_type=content_type)

    return Starlette(
        routes=[
            Route("/jobs", submit, methods=["POST"]),
            Route("/jobs", counts, methods=["GET"]),
            Route("/jobs/{job}", status, methods=["GET"]),
            Route("/jobs/{job}", forget, methods=["DELETE"]),
            Route("/jobs/{job}/result", result, methods=["GET"]),
            Route("/ready", is_ready),
            Route("/info", describe),
            Route("/metrics", prometheus),
        ]
    )


def _error(status: int, message: str) -> JSONResponse:
    return JSONResponse({"error": message}, status_code=status)


def _length(request: Request) -> int:
    """The body's declared size: a body of unknown size (chunked) is refused, as the size
    cap could not be checked before it is spooled."""
    value = request.headers.get("content-length")
    if value is None:
        raise RejectedError(411, "Content-Length required")
    try:
        return int(value)
    except ValueError:
        raise RejectedError(400, "bad Content-Length") from None

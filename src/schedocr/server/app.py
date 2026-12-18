"""The HTTP API (02-architecture §2.2).

    POST   /jobs[?id=...]     multipart, one or more ``file`` parts (PDFs, images): a job of
                              their pages in order -> 202 {"job", "pages", "deadline_s"}
    GET    /jobs              how many jobs are queued, running, done, failed
    GET    /jobs/{id}         a job's state
    GET    /jobs/{id}/result  its documents, once done (409 before; failed jobs have none)
    DELETE /jobs/{id}         forget an ended job and its documents
    GET    /ready             200 while the node serves, else 503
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
from schedocr.server.jobs import JobStore, State

FILE_FIELD = "file"
# Large documents: a few hundred page images.
MAX_FILES = 1000


def make_app(
    intake: Intake,
    store: JobStore,
    clock: Clock,
    ready: Callable[[], bool],
    info: Mapping[str, Any],
    metrics: Callable[[], tuple[bytes, str]] | None = None,
) -> Starlette:
    async def submit(request: Request) -> Response:
        arrival_ns = clock()
        form = await request.form(max_files=MAX_FILES)
        try:
            uploads = []
            for part in form.getlist(FILE_FIELD):
                if not isinstance(part, UploadFile):
                    return _error(400, f"{FILE_FIELD} parts must be files")
                uploads.append(Upload(part.filename or "", await part.read()))
            if not ready():
                return _error(503, "not serving")
            job = await run_in_threadpool(
                intake.accept, uploads, request.query_params.get("id"), arrival_ns
            )
        except RejectedError as e:
            return _error(e.status, str(e))
        finally:
            await form.close()
        return JSONResponse(
            {"job": job.job_id, "pages": len(job.pages), "deadline_s": job.deadline_ns / NS_PER_S},
            status_code=202,
        )

    async def counts(request: Request) -> Response:
        return JSONResponse(store.counts())

    async def status(request: Request) -> Response:
        record = store.get(request.path_params["job"])
        if record is None:
            return _error(404, "no such job")
        return JSONResponse(record.status())

    async def result(request: Request) -> Response:
        record = store.get(request.path_params["job"])
        if record is None:
            return _error(404, "no such job")
        if record.state is not State.DONE:
            return JSONResponse(record.status(), status_code=409)
        return JSONResponse(record.result())

    async def forget(request: Request) -> Response:
        job = request.path_params["job"]
        if store.get(job) is None:
            return _error(404, "no such job")
        if not store.forget(job):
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

"""The HTTP API (02-architecture §2.2) and the web interface.

    GET    /                  the web interface; its files are under /ui/
    POST   /jobs[?id=...]     a job of the pages of one or more multipart ``file`` parts, PDFs
                              or images -> 202 {"job", "pages", "deadline_in_s"}
                              400 bad id or files, 409 id used before, even by a forgotten job,
                              411 no Content-Length, 413 too many bytes, pages or pixels,
                              415 not a PDF or image, 503 not taking jobs
    GET    /jobs[?last=N]     the number of jobs in each state; with ``last``, also "jobs": the
                              last N accepted, newest first
    GET    /jobs/{id}         state, latency, on time, seconds to the deadline
    GET    /jobs/{id}/result  the documents of a done job; 409 not done yet, 410 failed
    GET    /jobs/{id}/archive the same as a ZIP of Markdown and figures; the Markdown alone once
                              the job's files are gone
    GET    /jobs/{id}/pages/{n}/image        page n, from 0, as the models saw it; ``px`` limits
                              its longest side
    GET    /jobs/{id}/pages/{n}/imgs/{name}  a figure of page n, as its Markdown links it
                              both 404 once the job's files are gone
    DELETE /jobs/{id}         forget an ended job and delete its files, except those under --out;
                              only the last 10 000 ended jobs are kept anyway
    GET    /ready             200 while the node takes jobs, else 503; connections wait while
                              the node warms up
    GET    /info              workflow, models, policies, budget, GPU
    GET    /metrics           Prometheus metrics

A job arrives when its request comes in, before the body is read, so upload time counts
against its deadline.
"""

from __future__ import annotations

import hashlib
import time
from collections.abc import Callable, Iterator, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import IO, Any
from urllib.parse import quote

from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile
from starlette.requests import ClientDisconnect, Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from schedocr.core.units import NS_PER_S, Clock
from schedocr.pages import VIEW_PX
from schedocr.server.archive import write_archive
from schedocr.server.assets import CONTENT_SECURITY_POLICY, INDEX, load_assets
from schedocr.server.intake import MAX_PAGES, Intake, RejectedError, Upload
from schedocr.server.jobs import JobRecord, JobStore, ShuttingDownError, State
from schedocr.server.spool import Spool
from schedocr.server.views import Draw
from schedocr.workflow.base import PageDocument, figure_link

FILE_FIELD = "file"
MAX_FILES = 1000  # a large document can be a few hundred page images
MAX_UPLOAD_BYTES = 1 << 30
MAX_LISTED = 1000  # jobs in one answer
# the answer to a result request for a job that is not done
NO_RESULT = {State.QUEUED: 409, State.RUNNING: 409, State.FAILED: 410}


@dataclass(frozen=True, slots=True)
class Answered:
    route: str  # the template, e.g. /jobs/{job}, or "unmatched"
    method: str
    path: str  # with its query string, if any
    status: int
    seconds: float  # to the last byte sent


OnRequest = Callable[[Answered], None]


def make_app(
    intake: Intake,
    store: JobStore,
    spool: Spool,
    draw: Draw,
    clock: Clock,
    ready: Callable[[], bool],
    info: Mapping[str, Any],
    metrics: Callable[[], tuple[bytes, str]] | None = None,
    on_request: OnRequest | None = None,
) -> ASGIApp:
    async def submit(request: Request) -> Response:
        arrival_ns = clock()  # before the body is read
        job_id = request.query_params.get("id")
        try:
            if not ready():
                raise RejectedError(503, "not taking jobs")
            if _length(request) > MAX_UPLOAD_BYTES:
                raise RejectedError(413, f"a job is at most {MAX_UPLOAD_BYTES} bytes")
            intake.check_id(job_id)
        except RejectedError as e:
            return _error(e.status, str(e))
        try:
            form = await request.form(max_files=MAX_FILES)  # file parts spill to disk
        except ClientDisconnect:  # only the log and the metrics see this answer
            return _error(400, "the upload broke off")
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
        body: dict[str, Any] = {str(state): n for state, n in store.counts().items()}
        if "last" in request.query_params:
            last = _number(request.query_params["last"], MAX_LISTED)
            if last is None:
                return _error(400, f"last is a number up to {MAX_LISTED}")
            now = clock()
            body["jobs"] = [_status(job, now) for job in store.latest(last)]
        return JSONResponse(body)

    async def status(request: Request) -> Response:
        job = store.get(request.path_params["job"])
        return _error(404, "no such job") if job is None else JSONResponse(_status(job, clock()))

    async def result(request: Request) -> Response:
        found = store.result(request.path_params["job"])
        if found is None:
            return _error(404, "no such job")
        job, documents = found
        if job.state is not State.DONE:
            return JSONResponse(_status(job, clock()), status_code=NO_RESULT[job.state])
        return JSONResponse(_result(job, documents))

    async def archive(request: Request) -> Response:
        found = store.result(request.path_params["job"])
        if found is None:
            return _error(404, "no such job")
        job, documents = found
        if job.state is not State.DONE:
            return _error(NO_RESULT[job.state], f"the job is {job.state}")
        name = Path(job.files[0]).stem if len(job.files) == 1 else job.job
        file = await run_in_threadpool(
            write_archive,
            name,
            [(index, doc.markdown) for index, doc in sorted(documents.items())],
            lambda index: spool.figures(job.job, index),
        )
        return StreamingResponse(
            _chunks(file),
            media_type="application/zip",
            headers={"content-disposition": f"attachment; filename*=UTF-8''{quote(name)}.zip"},
        )

    async def page_image(request: Request) -> Response:
        job, index = request.path_params["job"], _number(request.path_params["page"], MAX_PAGES)
        px = _number(request.query_params.get("px", str(VIEW_PX)), VIEW_PX)
        if not px:
            return _error(400, f"px is a number from 1 to {VIEW_PX}")
        ref, tag = None if index is None else spool.page(job, index), spool.tag(job)
        if ref is None or tag is None:
            return _error(404, "no such page, or its file is no longer kept")
        etag = f"{tag}-{index}-{px}"
        if _has(request, etag):
            return _not_modified(etag)
        try:
            data = await draw(ref, px)
        except Exception:
            if spool.tag(job) != tag:  # dropped meanwhile
                return _error(404, "no such page, or its file is no longer kept")
            raise
        return _file(data, "image/jpeg", etag)

    async def figure(request: Request) -> Response:
        job, index = request.path_params["job"], _number(request.path_params["page"], MAX_PAGES)
        name = request.path_params["name"]
        tag = spool.tag(job)
        figures = {} if index is None else await run_in_threadpool(spool.figures, job, index)
        path = figures.get(name)
        if path is None or tag is None:
            return _error(404, "no such figure, or its file is no longer kept")
        etag = f"{tag}-{index}-{hashlib.sha256(name.encode()).hexdigest()[:16]}"
        if _has(request, etag):
            return _not_modified(etag)
        try:
            data = await run_in_threadpool(path.read_bytes)
        except FileNotFoundError:  # dropped meanwhile
            return _error(404, "no such figure, or its file is no longer kept")
        return _file(data, "image/jpeg", etag)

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

    async def index(request: Request) -> Response:
        return _asset(request, INDEX)

    async def asset(request: Request) -> Response:
        return _asset(request, request.path_params["path"])

    def _asset(request: Request, path: str) -> Response:
        found = assets.get(path)
        if found is None:
            return _error(404, "no such file")
        if _has(request, found.etag):
            return _not_modified(found.etag)
        policy = {"content-security-policy": CONTENT_SECURITY_POLICY}
        return _file(found.data, found.media_type, found.etag, policy)

    async def prometheus(request: Request) -> Response:
        if metrics is None:
            return _error(404, "metrics are off")
        body, content_type = metrics()
        return Response(body, media_type=content_type)

    assets = load_assets()
    app = Starlette(
        routes=[
            Route("/", index),
            Route("/ui/{path:path}", asset),
            Route("/jobs", submit, methods=["POST"]),
            Route("/jobs", counts, methods=["GET"]),
            Route("/jobs/{job}", status, methods=["GET"]),
            Route("/jobs/{job}", forget, methods=["DELETE"]),
            Route("/jobs/{job}/result", result, methods=["GET"]),
            Route("/jobs/{job}/archive", archive, methods=["GET"]),
            Route("/jobs/{job}/pages/{page}/image", page_image, methods=["GET"]),
            Route("/jobs/{job}/pages/{page}/" + figure_link("{name}"), figure, methods=["GET"]),
            Route("/ready", is_ready),
            Route("/info", describe),
            Route("/metrics", prometheus),
        ]
    )
    return app if on_request is None else _Observed(app, on_request)


class _Observed:
    def __init__(self, app: ASGIApp, on_request: OnRequest) -> None:
        self._app = app
        self._on_request = on_request

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return
        start = time.perf_counter()
        status = 500  # unless a response starts

        async def sending(message: Message) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
            await send(message)

        try:
            await self._app(scope, receive, sending)
        finally:
            route = getattr(scope.get("route"), "path", None) or "unmatched"
            seconds = time.perf_counter() - start
            query = scope.get("query_string", b"").decode("latin-1")
            path = f"{scope['path']}?{query}" if query else scope["path"]
            self._on_request(Answered(route, scope["method"], path, status, seconds))


def _status(job: JobRecord, now_ns: int) -> dict[str, Any]:
    return {
        "job": job.job,
        "files": list(job.files),
        "submitted": job.submitted,
        "state": str(job.state),
        "pages": len(job.sizes),
        "pages_done": job.pages_done,
        "deadline_in_s": (job.deadline_ns - now_ns) / NS_PER_S,  # negative once passed
        "latency_s": None if job.latency_ns is None else job.latency_ns / NS_PER_S,
        "on_time": job.on_time,
        "reason": job.reason,
    }


def _result(job: JobRecord, documents: Mapping[int, PageDocument]) -> dict[str, Any]:
    return {
        "job": job.job,
        "pages": [
            {
                "index": index,
                "width": job.sizes[index][0],
                "height": job.sizes[index][1],
                "markdown": doc.markdown,
                "blocks": [
                    {**asdict(b), "image": b.image and figure_link(b.image)} for b in doc.blocks
                ],
            }
            for index, doc in sorted(documents.items())
        ],
    }


def _number(text: str, most: int) -> int | None:
    """``text`` as a whole number from 0 to ``most``, else None."""
    if not (text.isascii() and text.isdigit() and len(text) <= len(str(most))):
        return None
    return int(text) if int(text) <= most else None


def _has(request: Request, etag: str) -> bool:
    return f'"{etag}"' in request.headers.get("if-none-match", "")


def _file(
    data: bytes, media_type: str, etag: str, headers: Mapping[str, str] | None = None
) -> Response:
    """The client revalidates each time: after a restart, a job id may name another document."""
    return Response(
        data,
        media_type=media_type,
        headers={
            "etag": f'"{etag}"',
            "cache-control": "no-cache",
            "x-content-type-options": "nosniff",
            **(headers or {}),
        },
    )


def _not_modified(etag: str) -> Response:
    return Response(status_code=304, headers={"etag": f'"{etag}"', "cache-control": "no-cache"})


def _chunks(file: IO[bytes]) -> Iterator[bytes]:
    with file:
        while chunk := file.read(1 << 20):
            yield chunk


def _error(status: int, message: str) -> JSONResponse:
    return JSONResponse({"error": message}, status_code=status)


def _length(request: Request) -> int:
    """Refuses a chunked body, as its size is known only once it is spooled."""
    value = request.headers.get("content-length")
    if value is None:
        raise RejectedError(411, "Content-Length required")
    try:
        return int(value)
    except ValueError:
        raise RejectedError(400, "bad Content-Length") from None

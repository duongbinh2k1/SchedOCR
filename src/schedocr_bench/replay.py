"""One run of the bench: a trace replayed against a fresh server, into a result directory.

``out/`` gets ``config.json`` (the resolved run configuration), ``events.jsonl`` (every
decision and outcome, written by the server), ``pages/<job>/*.md`` and ``documents.jsonl``,
``client.jsonl`` and ``client.json`` (every send, and their summary), ``memory.json`` (the
memory check), ``server.log`` and ``verdict.json`` (whether the run is reported).
"""

from __future__ import annotations

import asyncio
import json
import logging
import shutil
import socket
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import httpx

from schedocr.config.loader import load_profiles
from schedocr.core.events import Ev
from schedocr.core.ids import JobId, PageId
from schedocr.core.jobs import Job, Page
from schedocr.core.units import GIB
from schedocr.eventlog import EventLog, read_events
from schedocr.node.build import NodeConfig, start_node
from schedocr.node.output import DocumentWriter
from schedocr.node.render import PageRef, render
from schedocr.node.sinks import LogSink
from schedocr.node.sources import Arrival, ScheduledJobs
from schedocr.runtime.budget import outside_allocator
from schedocr_bench import client
from schedocr_bench.memory_check import DeviceWatch, nvml_watch
from schedocr_bench.metrics import compute
from schedocr_bench.provenance import provenance
from schedocr_bench.trace import Trace
from schedocr_bench.verdict import VERDICT_FILE, write_verdict

log = logging.getLogger(__name__)

PROFILE_COPY = "profile.yaml"
EVENTS = "events.jsonl"
SERVER_LOG = "server.log"
READY_TIMEOUT_S = 900  # workers load and warm up a model each
STOP_TIMEOUT_S = 120


@dataclass(frozen=True, slots=True)
class RunConfig:
    node: NodeConfig
    out: Path
    pages_root: Path
    run_id: str = "run"
    # device memory sampled through the run and checked after it (04-experiments §4.1);
    # off for runs without a GPU
    watch_memory: bool = True
    overwrite: bool = False  # replace the results already in ``out``
    extra: dict[str, Any] = field(default_factory=dict)  # recorded only (e.g. the baseline)


def replay(trace: Trace, cfg: RunConfig) -> list[str]:
    """One run: a fresh ``schedocr serve`` with ``cfg.node``, sent ``trace`` over HTTP by an
    open-loop client; results into ``cfg.out``. Returns why the run is not reported (empty
    if it is)."""
    _start_run(trace, cfg)
    more = []
    with ExitStack() as stack:
        # device memory is watched from before the server starts its workers, so the
        # baseline is the GPU without them (04-experiments §4.1)
        watch = _watch(stack, cfg)
        port = _free_port()
        server = stack.enter_context(_server(cfg, port))
        base_url = f"http://127.0.0.1:{port}"
        _wait_ready(server, base_url, cfg.out / SERVER_LOG)
        info = httpx.get(f"{base_url}/info", timeout=10).json()
        _record(cfg.out, {"server": info})  # what the server says it runs
        try:
            played = asyncio.run(
                client.play(trace, cfg.pages_root, base_url, lambda: server.poll() is None)
            )
        except client.ServerGoneError:
            more.append(f"the server exited with {server.wait()} during the run ({SERVER_LOG})")
        else:
            server.terminate()  # the server finishes its jobs (none left) and exits
            code = server.wait(STOP_TIMEOUT_S)
            if code != 0:
                more.append(f"the server exited with {code} ({SERVER_LOG})")
            # each job's arrival as the server stamped it, on the same host clock (the
            # event log is complete once the server has exited)
            arrivals = {
                e["job"]: info["clock_origin_ns"] + e["arrival_ns"]
                for e in read_events(cfg.out / EVENTS, Ev.JOB_ARRIVED)
            }
            client.write(played, arrivals, cfg.out)
    _check_memory(watch, cfg)
    return write_verdict(cfg.out, more)


def replay_in_process(trace: Trace, cfg: RunConfig) -> list[str]:
    """The same run with the trace fed to the node loop directly, without HTTP (kept to
    check the server against it)."""
    _start_run(trace, cfg)
    arrivals, refs = trace_arrivals(trace, cfg.pages_root)
    with ExitStack() as stack:
        watch = _watch(stack, cfg)
        node = stack.enter_context(start_node(cfg.node, lambda page: render(refs[page.page_id])))
        events = stack.enter_context(EventLog(cfg.out / EVENTS, cfg.run_id))
        writer = stack.enter_context(DocumentWriter(cfg.out, refs))
        node.serve(ScheduledJobs(arrivals), [LogSink(events), writer])
    _check_memory(watch, cfg)
    return write_verdict(cfg.out)


def _start_run(trace: Trace, cfg: RunConfig) -> None:
    profiles = load_profiles(cfg.node.profile)
    prepare_out(cfg.out, cfg.overwrite)
    resolved = {
        **_jsonable(asdict(cfg.node)),
        **_jsonable({k: v for k, v in asdict(cfg).items() if k != "node"}),
        "trace": dict(trace.meta),
        **provenance(),
        "gpu": profiles.gpu,
        "context_bytes": profiles.context_bytes,
        "outside_allocator_bytes": outside_allocator(profiles.context_bytes),
    }
    (cfg.out / "config.json").write_text(json.dumps(resolved, indent=2), encoding="utf-8")
    # the profile as it was, so a run stays readable if the profile is re-measured
    shutil.copyfile(cfg.node.profile, cfg.out / PROFILE_COPY)


def _record(out: Path, more: dict[str, Any]) -> None:
    """Add to the run's config.json."""
    path = out / "config.json"
    path.write_text(
        json.dumps({**json.loads(path.read_text(encoding="utf-8")), **more}, indent=2),
        encoding="utf-8",
    )


def _watch(stack: ExitStack, cfg: RunConfig) -> DeviceWatch | None:
    if not cfg.watch_memory:
        return None
    return stack.enter_context(nvml_watch(cfg.out, cfg.node.device_index))


def _check_memory(watch: DeviceWatch | None, cfg: RunConfig) -> None:
    if watch is None:
        return
    reserved = compute(read_events(cfg.out / EVENTS)).reserved_peak_bytes
    check = watch.check(cfg.node.workers, cfg.node.budget_bytes, reserved)
    if not check.ok:
        log.warning("%s fails the memory check: %s", cfg.out, check.as_dict())


def serve_command(cfg: RunConfig, port: int) -> list[str]:
    """``schedocr serve`` with the run's node configuration."""
    node = cfg.node
    cmd = [
        sys.executable, "-m", "schedocr.cli", "serve",
        "--port", str(port),
        "--budget-gib", repr(node.budget_bytes / GIB),
        "--workers", str(node.workers),
        "--catalog", str(node.catalog),
        "--profile", str(node.profile),
        "--assembly-processes", str(node.assembly_processes),
        "--device", str(node.device_index),
        "--model-dir", str(node.model_dir),
        "--runtime", node.runtime,
        "--out", str(cfg.out),
        "--events", str(cfg.out / EVENTS),
        "--run-id", cfg.run_id,
        "--exit-with-parent",
    ]  # fmt: skip
    for switch, value in node.switches.items():
        cmd += ["--set", f"{switch}={value}"]
    for module in node.plugins:
        cmd += ["--plugin", module]
    return cmd


@contextmanager
def _server(cfg: RunConfig, port: int) -> Iterator[subprocess.Popen[bytes]]:
    with (cfg.out / SERVER_LOG).open("wb") as out:
        # a session of its own: a Ctrl-C at the bench reaches it once, from the bench
        proc = subprocess.Popen(
            serve_command(cfg, port), stdout=out, stderr=subprocess.STDOUT, start_new_session=True
        )
        try:
            yield proc
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(STOP_TIMEOUT_S)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


def _wait_ready(server: subprocess.Popen[bytes], base_url: str, server_log: Path) -> None:
    """Until the server answers /ready (its workers have warmed up)."""
    give_up = time.monotonic() + READY_TIMEOUT_S
    while time.monotonic() < give_up:
        if server.poll() is not None:
            tail = server_log.read_text(errors="replace")[-2000:]
            raise RuntimeError(f"the server exited with {server.returncode}:\n{tail}")
        try:
            if httpx.get(f"{base_url}/ready", timeout=1.0).status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(0.5)
    raise RuntimeError(f"the server was not ready after {READY_TIMEOUT_S} s")


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


# everything a run writes at the top of its directory, so that an overwrite leaves nothing of
# the run before (an old memory.json would decide whether the new run is reported)
RESULT_FILES = (
    "config.json",
    "events.jsonl",
    "documents.jsonl",
    "metrics.json",
    "memory.json",
    "nvidia-smi.before.txt",
    "nvidia-smi.after.txt",
    "client.jsonl",
    "client.json",
    SERVER_LOG,
    VERDICT_FILE,
    PROFILE_COPY,
)


def prepare_out(out: Path, overwrite: bool) -> None:
    """A result directory holds one run: refuse to mix runs, or clear the old one."""
    existing = [out / name for name in RESULT_FILES if (out / name).exists()]
    if existing and not overwrite:
        raise FileExistsError(f"{out} already holds a run; choose another directory or overwrite")
    for path in existing:
        path.unlink()
    if (out / "pages").is_dir():
        for md in (out / "pages").glob("*.md"):
            md.unlink()
    out.mkdir(parents=True, exist_ok=True)


def trace_arrivals(trace: Trace, root: Path) -> tuple[list[Arrival], dict[PageId, PageRef]]:
    arrivals = []
    refs: dict[PageId, PageRef] = {}
    for tj in trace.jobs:
        job_id = JobId(tj.job)
        pages = []
        for i, tp in enumerate(tj.pages):
            page = Page(PageId(f"{tj.job}-p{i}"), job_id, i, tp.width, tp.height)
            refs[page.page_id] = PageRef(root / tp.path, tp.index)
            pages.append(page)
        arrivals.append(Arrival(tj.at_ns, Job.arrive(job_id, tuple(pages), tj.at_ns)))
    return arrivals, refs


def _jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, tuple | list):
        return [_jsonable(v) for v in value]
    return value

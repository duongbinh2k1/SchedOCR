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
from schedocr.core.units import GIB
from schedocr.eventlog import read_events
from schedocr.node.build import NodeConfig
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
STOP_TIMEOUT_S = 300  # the workers stop one by one (up to a minute each)
CRASHED = "CRASHED"  # a run that broke off: a verdict problem starting with it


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
    port: int = 0  # the server's port; 0: any free one (8000: where Prometheus looks)
    extra: dict[str, Any] = field(default_factory=dict)  # recorded only (e.g. the baseline)


def replay(trace: Trace, cfg: RunConfig) -> list[str]:
    """One run: a fresh ``schedocr serve`` with ``cfg.node``, sent ``trace`` over HTTP by an
    open-loop client; results into ``cfg.out``. Returns why the run is not reported (empty
    if it is). Every run that started gets a verdict; one that broke off has a problem
    starting with ``CRASHED`` (the scripts run it again)."""
    _start_run(trace, cfg)
    more: list[str] = []
    watch: DeviceWatch | None = None
    try:
        with ExitStack() as stack:
            # device memory is watched from before the server starts its workers, so the
            # baseline is the GPU without them (04-experiments §4.1)
            watch = _watch(stack, cfg)
            more += _serve_and_play(stack, trace, cfg)
        _check_memory(watch, cfg)
    except Exception as e:
        log.exception("%s: the run broke off", cfg.out)
        more.append(f"{CRASHED}: {e!r}")
    return write_verdict(cfg.out, more)


def _serve_and_play(stack: ExitStack, trace: Trace, cfg: RunConfig) -> list[str]:
    if cfg.port and not _port_free(cfg.port):
        raise RuntimeError(f"port {cfg.port} is taken: another server would answer for this run")
    port = cfg.port or _free_port()
    server = stack.enter_context(_server(cfg, port))
    base_url = f"http://127.0.0.1:{port}"
    _wait_ready(server, base_url, cfg.out / SERVER_LOG)
    info = httpx.get(f"{base_url}/info", timeout=10).json()
    _record(cfg.out, {"server": info})  # what the server says it runs, budget split included
    try:
        played = asyncio.run(
            client.play(trace, cfg.pages_root, base_url, lambda: server.poll() is None)
        )
    except client.ServerGoneError:
        return [f"the server exited with {server.wait()} during the run ({SERVER_LOG})"]
    except client.ServerStuckError as e:
        server.kill()
        server.wait()
        return [f"{e} ({SERVER_LOG})"]
    # whether something (Prometheus, with PORT=8000) scraped the server during the run: it
    # costs the server a little CPU, so latencies are compared between runs alike in this
    _record(cfg.out, {"metrics_scrapes": _scrapes(base_url)})
    more = []
    server.terminate()  # the server finishes its jobs (none left) and exits
    try:
        code = server.wait(STOP_TIMEOUT_S)
        if code != 0:
            more.append(f"the server exited with {code} ({SERVER_LOG})")
    except subprocess.TimeoutExpired:
        server.kill()
        server.wait()
        more.append(f"the server did not stop within {STOP_TIMEOUT_S:.0f} s ({SERVER_LOG})")
    # each job's arrival as the server stamped it, on the same host clock (the event log
    # is complete once the server has exited)
    arrivals = {
        e["job"]: info["clock_origin_ns"] + e["arrival_ns"]
        for e in read_events(cfg.out / EVENTS, Ev.JOB_ARRIVED)
    }
    client.write(played, arrivals, cfg.out)
    return more


def _scrapes(base_url: str) -> int | None:
    """How many times /metrics was answered so far (this request is counted once answered,
    so not here); None if the server would not say."""
    try:
        text = httpx.get(f"{base_url}/metrics", timeout=10).text
    except httpx.HTTPError:
        return None
    return scrapes_in(text)


def scrapes_in(metrics_text: str) -> int:
    total = 0.0
    for line in metrics_text.splitlines():
        if line.startswith("schedocr_http_requests_total{") and 'route="/metrics"' in line:
            total += float(line.rsplit(" ", 1)[1])
    return int(total)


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
                # still up: the run was given up (an error, Ctrl-C) and is not reported, so
                # there is nothing to drain for (a signal would have the server finish its
                # jobs first); its workers and assembly processes exit with it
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


def _port_free(port: int) -> bool:
    try:
        with socket.create_server(("127.0.0.1", port)):
            return True
    except OSError:
        return False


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
    shutil.rmtree(out / "pages", ignore_errors=True)
    out.mkdir(parents=True, exist_ok=True)


def _jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, tuple | list):
        return [_jsonable(v) for v in value]
    return value

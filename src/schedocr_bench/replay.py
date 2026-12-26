"""One run of the bench: a trace replayed against a fresh server, into a result directory.
What the directory then holds: ``rundir``.
"""

from __future__ import annotations

import asyncio
import logging
import shutil
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager, suppress
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import httpx

from schedocr.config.loader import load_profiles
from schedocr.core.events import Ev
from schedocr.core.units import GIB
from schedocr.eventlog import read_events
from schedocr.node.build import NodeConfig
from schedocr_bench import client, rundir
from schedocr_bench.cpu_check import CpuWatch
from schedocr_bench.memory_check import DeviceWatch, nvml_watch
from schedocr_bench.metrics import compute
from schedocr_bench.provenance import provenance
from schedocr_bench.trace import Trace
from schedocr_bench.verdict import write_verdict

log = logging.getLogger(__name__)

READY_TIMEOUT_S = 900  # workers load and warm up a model each
STOP_TIMEOUT_S = 300  # the workers stop one by one (up to a minute each)
SCRAPE_EVERY_S = 5.0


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
    if it is). Every run that started gets a verdict, also one that broke off."""
    _start_run(trace, cfg)
    more: list[str] = []
    broke_off = False
    watch: DeviceWatch | None = None
    try:
        with CpuWatch(cfg.out), ExitStack() as stack:
            # device memory is watched from before the server starts its workers, so the
            # baseline is the GPU without them (04-experiments §4.1)
            watch = _watch(stack, cfg)
            more += _serve_and_play(stack, trace, cfg)
        _check_memory(watch, cfg)
    except Exception as e:
        log.exception("%s: the run broke off", cfg.out)
        more.append(f"the run broke off: {e!r}")
        broke_off = True
    return write_verdict(cfg.out, more, broke_off)


def _serve_and_play(stack: ExitStack, trace: Trace, cfg: RunConfig) -> list[str]:
    if cfg.port and not _port_free(cfg.port):
        raise RuntimeError(f"port {cfg.port} is taken: another server would answer for this run")
    port = cfg.port or _free_port()
    server = stack.enter_context(_server(cfg, port))
    base_url = f"http://127.0.0.1:{port}"
    _wait_ready(server, base_url, cfg.out / rundir.SERVER_LOG)
    info = httpx.get(f"{base_url}/info", timeout=10).json()
    rundir.record(cfg.out, {"server": info})  # what the server says it runs, budget split included
    try:
        with _monitored(base_url):
            played = asyncio.run(
                client.play(trace, cfg.pages_root, base_url, lambda: server.poll() is None)
            )
    except client.ServerGoneError:
        return [f"the server exited with {server.wait()} during the run ({rundir.SERVER_LOG})"]
    except client.ServerStuckError as e:
        server.kill()
        server.wait()
        return [f"{e} ({rundir.SERVER_LOG})"]
    more = []
    server.terminate()  # the server finishes its jobs (none left) and exits
    try:
        code = server.wait(STOP_TIMEOUT_S)
        if code != 0:
            more.append(f"the server exited with {code} ({rundir.SERVER_LOG})")
    except subprocess.TimeoutExpired:
        server.kill()
        server.wait()
        more.append(f"the server did not stop within {STOP_TIMEOUT_S:.0f} s ({rundir.SERVER_LOG})")
    # each job's arrival as the server stamped it, on the same host clock (the event log
    # is complete once the server has exited)
    arrivals = {
        e["job"]: info["clock_origin_ns"] + e["arrival_ns"]
        for e in read_events(cfg.out / rundir.EVENTS, Ev.JOB_ARRIVED)
    }
    client.write(played, arrivals, cfg.out)
    return more


@contextmanager
def _monitored(base_url: str) -> Iterator[None]:
    """Reads /metrics as often as Prometheus does (deploy/prometheus): it costs the server a
    little CPU, and so costs every run the same, whether `make monitoring` is up or not."""
    stop = threading.Event()

    def read() -> None:
        while not stop.wait(SCRAPE_EVERY_S):
            with suppress(httpx.HTTPError):
                httpx.get(f"{base_url}/metrics", timeout=10)

    thread = threading.Thread(target=read, name="scrape", daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join()


def _start_run(trace: Trace, cfg: RunConfig) -> None:
    profiles = load_profiles(cfg.node.profile)
    rundir.prepare(cfg.out, cfg.overwrite)
    resolved = {
        **_jsonable(asdict(cfg.node)),
        **_jsonable({k: v for k, v in asdict(cfg).items() if k != "node"}),
        "trace": dict(trace.meta),
        **provenance(),
        "gpu": profiles.gpu,
        "context_bytes": profiles.context_bytes,
    }
    rundir.write(cfg.out, rundir.CONFIG, resolved)
    # the profile as it was, so a run stays readable if the profile is re-measured
    shutil.copyfile(cfg.node.profile, cfg.out / rundir.PROFILE)


def _watch(stack: ExitStack, cfg: RunConfig) -> DeviceWatch | None:
    if not cfg.watch_memory:
        return None
    return stack.enter_context(nvml_watch(cfg.out, cfg.node.device_index))


def _check_memory(watch: DeviceWatch | None, cfg: RunConfig) -> None:
    if watch is None:
        return
    reserved = compute(read_events(cfg.out / rundir.EVENTS)).reserved_peak_bytes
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
        "--events", str(cfg.out / rundir.EVENTS),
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
    with (cfg.out / rundir.SERVER_LOG).open("wb") as out:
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


def _jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, tuple | list):
        return [_jsonable(v) for v in value]
    return value

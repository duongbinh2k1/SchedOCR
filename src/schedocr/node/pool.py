"""Worker pools: how the node reaches its workers.

``ProcessPool`` runs each worker in its own process behind a ZeroMQ socket (production).
``InProcessPool`` calls :class:`~schedocr.worker.worker.Worker` objects directly (tests,
debugging). The node loop sees only :class:`WorkerPool`.
"""

from __future__ import annotations

import itertools
import logging
import multiprocessing as mp
import shutil
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import Enum, auto
from multiprocessing.process import BaseProcess
from typing import Protocol, TypeAlias

import zmq

from schedocr import timeouts
from schedocr.core.commands import Result, WorkerDied
from schedocr.core.ids import WorkerId
from schedocr.worker.process import WorkerConfig, serve
from schedocr.worker.protocol import Ping, Ready, Request, Stop, decode_reply, encode
from schedocr.worker.worker import Worker

log = logging.getLogger(__name__)

READY_POLL_MS = 200
EXIT_S = 5  # for a process that said it is exiting, or was told to


@dataclass(frozen=True, slots=True)
class WorkerStarted:
    """A restarted worker is ready, with nothing loaded."""

    worker: WorkerId


@dataclass(frozen=True, slots=True)
class StartFailed:
    """A restarted worker could not start: it is still down."""

    worker: WorkerId
    reason: str


News: TypeAlias = Result | WorkerStarted | StartFailed


class WorkerPool(Protocol):
    def send(self, worker: WorkerId, request: Request) -> None:
        """Start a request; the worker must have replied to the previous one."""
        ...

    def receive(self, timeout_ms: int) -> list[News]:
        """What the workers replied and what became of them, in that order, as soon as there
        is anything; nothing after ``timeout_ms``."""
        ...

    def restart(self, worker: WorkerId) -> None:
        """Replace a worker that died, or did not start, by a fresh one, without waiting for
        it: ``receive`` says when it is ready or could not start."""
        ...

    @property
    def starting(self) -> bool:
        """Some restarted worker is not ready yet."""
        ...

    def close(self) -> None: ...


class InProcessPool:
    """Runs each request at once; the reply is ready on the next ``receive``."""

    def __init__(self, workers: Sequence[Worker]) -> None:
        self._workers = {w.worker_id: w for w in workers}
        self._news: list[News] = []

    def send(self, worker: WorkerId, request: Request) -> None:
        w = self._workers[worker]
        for page_id in request.drop:
            w.drop_page(page_id)
        for page_id, image in request.put.items():
            w.put_page(page_id, image)
        self._news.append(w.handle(request.command))

    def receive(self, timeout_ms: int) -> list[News]:
        news, self._news = self._news, []
        return news

    def restart(self, worker: WorkerId) -> None:
        # an in-process worker that died took the process with it
        self._news.append(StartFailed(worker, "an in-process worker cannot be restarted"))

    @property
    def starting(self) -> bool:
        return False

    def close(self) -> None:
        pass


class _State(Enum):
    STARTING = auto()  # its process runs, its socket is not connected yet
    WARMING_UP = auto()  # connected, and asked to answer when it is ready
    IDLE = auto()
    BUSY = auto()  # has a request to answer
    GONE = auto()  # its process has ended and its socket is closed


@dataclass(slots=True, eq=False)
class _WorkerProcess:
    """One worker's process, from its start to its end; a restart makes another."""

    worker: WorkerId
    process: BaseProcess
    sock: zmq.Socket[bytes]
    state: _State = _State.STARTING
    since: float = field(default_factory=time.monotonic)

    @property
    def starting(self) -> bool:
        return self.state in (_State.STARTING, _State.WARMING_UP)


class ProcessPool:
    """One process per worker, each with a REQ socket on the node side. A worker is ready
    when it answers a ``Ping`` (its runtime configured): at start the pool waits for all of
    them; a restarted one is watched by ``receive`` while the others go on working."""

    def __init__(self, configs: Sequence[WorkerConfig]) -> None:
        self._configs = {cfg.worker_id: cfg for cfg in configs}
        self._processes: dict[WorkerId, _WorkerProcess] = {}
        self._news: list[News] = []  # not yet returned by receive()
        self._serial = itertools.count()
        self._ctx = zmq.Context()
        # sockets in a directory only this user can enter: replies are unpickled, so no
        # other local user may connect (a TCP port on 127.0.0.1 is open to every one)
        self._dir = tempfile.mkdtemp(prefix="schedocr-")
        try:
            for worker in self._configs:
                self._spawn(worker)
            self._wait_until_ready()
        except BaseException:  # nobody holds the pool yet, so nobody else can close it
            self.close()
            raise

    def _wait_until_ready(self) -> None:
        while self.starting:
            for news in self.receive(READY_POLL_MS):
                match news:
                    case StartFailed():
                        raise RuntimeError(f"{news.worker} did not start: {news.reason}")
                    case WorkerDied():
                        raise RuntimeError(
                            f"{news.worker} died before the others were ready: {news.reason}"
                        )

    def _spawn(self, worker: WorkerId) -> None:
        sock = self._ctx.socket(zmq.REQ)
        sock.setsockopt(zmq.LINGER, 0)
        endpoint = f"ipc://{self._dir}/{worker}-{next(self._serial)}"
        sock.bind(endpoint)
        spawn = mp.get_context("spawn")  # the runtime must configure before its framework loads
        process = spawn.Process(
            target=serve,
            args=(self._configs[worker], endpoint),
            name=f"schedocr-{worker}",
            daemon=True,
        )
        process.start()
        self._processes[worker] = _WorkerProcess(worker, process, sock)

    def restart(self, worker: WorkerId) -> None:
        if (state := self._processes[worker].state) is not _State.GONE:
            raise RuntimeError(f"{worker} is {state.name.lower()}, not gone")
        self._spawn(worker)

    @property
    def starting(self) -> bool:
        return any(p.starting for p in self._processes.values())

    def send(self, worker: WorkerId, request: Request) -> None:
        p = self._processes[worker]
        if p.state is not _State.IDLE:
            raise RuntimeError(f"{worker} is {p.state.name.lower()}, not idle")
        try:
            # never block: with the worker's process gone there is no peer to take it
            p.sock.send(encode(request), zmq.NOBLOCK, copy=False)
        except zmq.Again:
            self._end(p)
            reason = f"process gone (exit code {p.process.exitcode})"
            self._news.append(WorkerDied(worker, reason, sent=False))
            return
        p.state = _State.BUSY

    def receive(self, timeout_ms: int) -> list[News]:
        watched = {p.sock: p for p in self._processes.values() if p.state is not _State.GONE}
        poller = zmq.Poller()
        for sock, p in watched.items():
            poller.register(sock, zmq.POLLIN)
            if p.state is _State.STARTING:
                self._ping(p)
        for sock, _ in poller.poll(0 if self._news else timeout_ms):
            self._answered(watched[sock], sock.recv())
        for p in watched.values():  # after their replies: those are what happened first
            if p.state is not _State.GONE:
                self._check(p)
        news, self._news = self._news, []
        return news

    def _ping(self, p: _WorkerProcess) -> None:
        """Ask a new worker to answer when it is ready, once it is connected (until then a
        REQ socket's send would block)."""
        if p.sock.poll(0, zmq.POLLOUT):
            try:
                p.sock.send(encode(Ping()), zmq.NOBLOCK)
            except zmq.Again:
                return  # it went away again: _check finds out
            p.state = _State.WARMING_UP

    def _answered(self, p: _WorkerProcess, data: bytes) -> None:
        reply = decode_reply(data)
        p.state = _State.IDLE
        if isinstance(reply, Ready):
            self._news.append(WorkerStarted(p.worker))
            return
        if isinstance(reply, WorkerDied):  # its last words; it exits by itself
            self._end(p, exiting=True)
        self._news.append(reply)

    def _check(self, p: _WorkerProcess) -> None:
        """Notice a process that ended without a word (killed, a crash, its time limit),
        busy or not, and a start that takes too long."""
        if not p.process.is_alive():
            code = p.process.exitcode
            if p.starting:
                self._start_failed(p, f"exited with {code}")
            else:
                self._end(p)
                self._news.append(WorkerDied(p.worker, f"process exited with {code}"))
        elif p.starting and time.monotonic() - p.since >= timeouts.WORKER_START_S:
            self._start_failed(p, "timed out")

    def _start_failed(self, p: _WorkerProcess, reason: str) -> None:
        log.error("%s did not start: %s", p.worker, reason)
        self._end(p)
        self._news.append(StartFailed(p.worker, reason))

    def _end(self, p: _WorkerProcess, *, exiting: bool = False) -> None:
        """The process is over before anything replaces it: it may hold device memory."""
        p.state = _State.GONE
        p.sock.close()
        if exiting:
            p.process.join(EXIT_S)
        _stop(p.process)

    def close(self) -> None:
        """Idle workers are told to stop and have ``WORKER_STOP_S`` to do it; one that is
        starting, or has a request to answer, is terminated."""
        stopping = []
        for p in self._processes.values():
            if p.state is _State.IDLE:
                try:
                    p.sock.send(encode(Stop()), zmq.NOBLOCK)
                except zmq.ZMQError:
                    continue  # its process is gone
                stopping.append(p)
        give_up = time.monotonic() + timeouts.WORKER_STOP_S
        for p in stopping:
            p.process.join(max(0.0, give_up - time.monotonic()))
            if p.process.is_alive():
                log.warning("%s did not stop; terminating it", p.worker)
        for p in self._processes.values():
            _stop(p.process)
        # every socket, also one of a worker that was never set up: term() alone would wait
        self._ctx.destroy(linger=0)
        shutil.rmtree(self._dir, ignore_errors=True)


def _stop(process: BaseProcess) -> None:
    """Stop a process for good: terminated, killed if it does not exit (stuck in a driver
    call, say)."""
    if process.is_alive():
        process.terminate()
        process.join(EXIT_S)
    if process.is_alive():
        process.kill()
        process.join(EXIT_S)
    if process.is_alive():  # in an uninterruptible call: it goes when the call returns
        # it may keep device memory (the next run then finds the GPU busy) and hold up
        # this process's exit
        log.error("%s did not exit after SIGKILL; it may hold device memory", process.name)

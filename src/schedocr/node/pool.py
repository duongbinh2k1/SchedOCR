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
from multiprocessing.process import BaseProcess
from typing import Protocol

import zmq

from schedocr.core.commands import Result, WorkerDied
from schedocr.core.ids import WorkerId
from schedocr.worker.process import WorkerConfig, serve
from schedocr.worker.protocol import Ping, Ready, Request, Stop, Stopped, decode_reply, encode
from schedocr.worker.worker import Worker

log = logging.getLogger(__name__)

STOP_TIMEOUT_MS = 30_000
READY_TIMEOUT_MS = 300_000  # importing the framework and initialising the GPU
READY_POLL_MS = 200


class WorkerPool(Protocol):
    def send(self, worker: WorkerId, request: Request) -> None:
        """Start a request; the worker must have replied to the previous one."""
        ...

    def receive(self, timeout_ms: int) -> list[Result]:
        """Replies that arrived within ``timeout_ms`` (may be empty)."""
        ...

    def restart(self, worker: WorkerId) -> None:
        """Start replacing a dead worker by a fresh one, without waiting for it:
        ``started`` says when it is ready or could not start."""
        ...

    @property
    def starting(self) -> bool:
        """Some restarted worker is not ready yet."""
        ...

    def started(self) -> list[tuple[WorkerId, str | None]]:
        """Restarted workers that became ready (None) or could not start (why) since the
        last call."""
        ...

    def close(self) -> None: ...


class InProcessPool:
    """Runs each request at once; the reply is ready on the next ``receive``."""

    def __init__(self, workers: Sequence[Worker]) -> None:
        self._workers = {w.worker_id: w for w in workers}
        self._replies: list[Result] = []
        self._started: list[tuple[WorkerId, str | None]] = []

    @property
    def workers(self) -> Sequence[WorkerId]:
        """For tests only: its workers (the node never asks, the planner knows them)."""
        return list(self._workers)

    def send(self, worker: WorkerId, request: Request) -> None:
        w = self._workers[worker]
        for page_id in request.drop:
            w.drop_page(page_id)
        for page_id, image in request.put.items():
            w.put_page(page_id, image)
        self._replies.append(w.handle(request.command))

    def receive(self, timeout_ms: int) -> list[Result]:
        replies, self._replies = self._replies, []
        return replies

    def restart(self, worker: WorkerId) -> None:
        # an in-process worker that died took the process with it
        self._started.append((worker, "an in-process worker cannot be restarted"))

    @property
    def starting(self) -> bool:
        return False

    def started(self) -> list[tuple[WorkerId, str | None]]:
        started, self._started = self._started, []
        return started

    def close(self) -> None:
        pass


class ProcessPool:
    """One process per worker, each with a REQ socket on the node side. A worker is ready
    when it answers a ``Ping`` (its runtime configured): at start the pool waits for all of
    them; a restarted worker is watched by ``receive`` while the others go on working."""

    def __init__(self, configs: Sequence[WorkerConfig]) -> None:
        self._serial = itertools.count()
        self._ctx = zmq.Context()
        self._configs = {cfg.worker_id: cfg for cfg in configs}
        self._socks: dict[WorkerId, zmq.Socket[bytes]] = {}
        self._procs: dict[WorkerId, BaseProcess] = {}
        self._busy: set[WorkerId] = set()
        self._died: list[WorkerDied] = []  # found dead when a request was sent
        self._poller = zmq.Poller()
        self._by_sock: dict[zmq.Socket[bytes], WorkerId] = {}
        self._starting: dict[WorkerId, float] = {}  # not ready yet: since when (monotonic)
        self._pinged: set[WorkerId] = set()  # ... and sent a Ping
        self._started: list[tuple[WorkerId, str | None]] = []
        # sockets in a directory only this user can enter: replies are unpickled, so no
        # other local user may connect (a TCP port on 127.0.0.1 is open to every one)
        self._dir = tempfile.mkdtemp(prefix="schedocr-")
        try:
            self._start_all()
        except BaseException:  # nobody holds the pool yet, so nobody else can close it
            self.close()
            raise

    def _start_all(self) -> None:
        for worker in self._configs:
            self._spawn(worker)
        died: list[Result] = []  # a worker that was ready, and died before the others were
        while self._starting:
            died += self.receive(READY_POLL_MS)
        failures = [f"{w} did not start: {why}" for w, why in self.started() if why is not None]
        failures += [
            f"{r.worker} died before the others were ready: {r.reason}"
            for r in died
            if isinstance(r, WorkerDied)
        ]
        if failures:
            raise RuntimeError("; ".join(failures))

    def _spawn(self, worker: WorkerId) -> None:
        sock = self._ctx.socket(zmq.REQ)
        sock.setsockopt(zmq.LINGER, 0)
        endpoint = f"ipc://{self._dir}/{worker}-{next(self._serial)}"
        sock.bind(endpoint)
        spawn = mp.get_context("spawn")  # the runtime must configure before its framework loads
        proc = spawn.Process(
            target=serve,
            args=(self._configs[worker], endpoint),
            name=f"schedocr-{worker}",
            daemon=True,
        )
        self._procs[worker] = proc  # before it starts: close() must find it
        proc.start()
        self._socks[worker] = sock
        self._poller.register(sock, zmq.POLLIN)
        self._by_sock[sock] = worker
        self._starting[worker] = time.monotonic()

    def _watch_starts(self) -> None:
        """Ping each starting worker once it is connected (a REQ socket's send would block
        until then); give up on one that exited or took too long."""
        for worker, since in list(self._starting.items()):
            proc = self._procs[worker]
            if not proc.is_alive():
                self._start_failed(worker, f"exited with {proc.exitcode}")
            elif (time.monotonic() - since) * 1000 >= READY_TIMEOUT_MS:
                self._start_failed(worker, "timed out")
            elif worker not in self._pinged and self._socks[worker].poll(0, zmq.POLLOUT):
                try:
                    self._socks[worker].send(encode(Ping()), zmq.NOBLOCK)
                except zmq.Again:
                    continue  # it went away again: the process check above finds out
                self._pinged.add(worker)

    def _start_done(self, worker: WorkerId, failure: str | None) -> None:
        del self._starting[worker]
        self._pinged.discard(worker)
        self._started.append((worker, failure))

    def _start_failed(self, worker: WorkerId, failure: str) -> None:
        log.error("%s did not start: %s", worker, failure)
        self._start_done(worker, failure)
        self._discard(worker)

    def restart(self, worker: WorkerId) -> None:
        _stop(self._procs[worker])  # first: it may hold device memory the new one needs
        self._forget(worker)
        self._socks[worker].close()
        # a start of this worker not yet taken by started() is the old process's, now gone
        self._starting.pop(worker, None)
        self._pinged.discard(worker)
        self._started = [(w, why) for w, why in self._started if w != worker]
        self._spawn(worker)

    @property
    def starting(self) -> bool:
        return bool(self._starting)

    def started(self) -> list[tuple[WorkerId, str | None]]:
        started, self._started = self._started, []
        return started

    def _discard(self, worker: WorkerId) -> None:
        """A worker that failed to start: gone for good, its process stopped (it may hold
        device memory) and its socket closed."""
        _stop(self._procs[worker])
        self._forget(worker)
        self._socks[worker].close()

    @property
    def workers(self) -> Sequence[WorkerId]:
        """For tests only: the workers with a process, up or starting (not one that failed
        to start or died and was not restarted); the node never asks, the planner knows."""
        return [
            w
            for w, sock in self._socks.items()
            if not sock.closed and (w in self._starting or self._procs[w].is_alive())
        ]

    def send(self, worker: WorkerId, request: Request) -> None:
        if worker in self._busy:
            raise RuntimeError(f"{worker} has not answered its previous request")
        try:
            # never block: with the worker's process gone there is no peer to take it
            self._socks[worker].send(encode(request), zmq.NOBLOCK, copy=False)
        except zmq.Again:
            proc = self._procs[worker]
            proc.join(timeout=1)
            self._died.append(
                WorkerDied(worker, f"process gone (exit code {proc.exitcode})", sent=False)
            )
            self._forget(worker)
            return
        self._busy.add(worker)

    def receive(self, timeout_ms: int) -> list[Result]:
        self._watch_starts()
        replies: list[Result] = [*self._died]
        self._died.clear()
        for sock, _ in self._poller.poll(0 if replies else timeout_ms):
            worker = self._by_sock[sock]
            reply = decode_reply(sock.recv())
            if worker in self._starting:
                self._start_done(worker, None if isinstance(reply, Ready) else f"{reply}")
                if not isinstance(reply, Ready):
                    self._discard(worker)
                continue
            self._busy.discard(worker)
            if isinstance(reply, (Ready, Stopped)):
                continue
            if isinstance(reply, WorkerDied):
                self._forget(worker)
            replies.append(reply)
        for worker in list(self._by_sock.values()):  # busy or idle
            if worker in self._starting:
                continue  # watched by _watch_starts
            proc = self._procs[worker]
            if not proc.is_alive():  # died without a word (killed, segfault)
                replies.append(WorkerDied(worker, f"process exited with {proc.exitcode}"))
                self._forget(worker)
        return replies

    def close(self) -> None:
        stopping: set[WorkerId] = set()  # told to stop: given time to exit
        watched = set(self._by_sock.values())  # not one known dead, maybe still exiting
        for worker, sock in list(self._socks.items()):
            if (
                sock.closed
                or worker in self._busy
                or worker not in watched
                or not self._procs[worker].is_alive()
            ):
                continue
            try:
                # never block here: a worker that never connected, or a socket mid-exchange,
                # is simply terminated below
                sock.send(encode(Stop()), zmq.NOBLOCK)
            except zmq.ZMQError:
                continue
            stopping.add(worker)
            if sock.poll(STOP_TIMEOUT_MS):
                sock.recv()
        for worker, proc in self._procs.items():
            if proc.pid is None:
                continue  # never started
            # a busy worker, or one that never connected, is not waited for
            proc.join(timeout=STOP_TIMEOUT_MS / 1000 if worker in stopping else 0)
            if proc.is_alive():
                log.warning("%s did not stop; terminating it", proc.name)
                _stop(proc)
        # every socket, also one whose worker failed to start: term() alone would wait for it
        self._ctx.destroy(linger=0)
        shutil.rmtree(self._dir, ignore_errors=True)

    def _forget(self, worker: WorkerId) -> None:
        self._busy.discard(worker)
        sock = self._socks[worker]
        if sock in self._by_sock:
            self._poller.unregister(sock)
            del self._by_sock[sock]
        self._procs[worker].join(timeout=5)


def _stop(proc: BaseProcess) -> None:
    """Stop a process for good: terminated, killed if it does not exit (stuck in a driver
    call, say)."""
    if proc.is_alive():
        proc.terminate()
        proc.join(timeout=5)
    if proc.is_alive():
        proc.kill()
        proc.join(timeout=5)
    if proc.is_alive():  # in an uninterruptible call: it goes when the call returns
        # it may keep device memory (the next run then finds the GPU busy) and hold up
        # this process's exit
        log.error("%s did not exit after SIGKILL; it may still hold device memory", proc.name)

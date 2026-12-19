"""Worker pools: how the node reaches its workers.

``ProcessPool`` runs each worker in its own process behind a ZeroMQ socket (production).
``InProcessPool`` calls :class:`~schedocr.worker.worker.Worker` objects directly (tests,
debugging). The node loop sees only :class:`WorkerPool`.
"""

from __future__ import annotations

import logging
import multiprocessing as mp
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
    @property
    def workers(self) -> Sequence[WorkerId]: ...

    def send(self, worker: WorkerId, request: Request) -> None:
        """Start a request; the worker must have replied to the previous one."""
        ...

    def receive(self, timeout_ms: int) -> list[Result]:
        """Replies that arrived within ``timeout_ms`` (may be empty)."""
        ...

    def restart(self, worker: WorkerId) -> bool:
        """Replace a dead worker by a fresh one (blocks until it is ready); False if it
        cannot be restarted."""
        ...

    def close(self) -> None: ...


class InProcessPool:
    """Runs each request at once; the reply is ready on the next ``receive``."""

    def __init__(self, workers: Sequence[Worker]) -> None:
        self._workers = {w.worker_id: w for w in workers}
        self._replies: list[Result] = []

    @property
    def workers(self) -> Sequence[WorkerId]:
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

    def restart(self, worker: WorkerId) -> bool:
        return False  # an in-process worker that died took the process with it

    def close(self) -> None:
        pass


class ProcessPool:
    """One process per worker, each with a REQ socket on the node side."""

    def __init__(self, configs: Sequence[WorkerConfig]) -> None:
        self._ctx = zmq.Context()
        self._configs = {cfg.worker_id: cfg for cfg in configs}
        self._socks: dict[WorkerId, zmq.Socket[bytes]] = {}
        self._procs: dict[WorkerId, BaseProcess] = {}
        self._busy: set[WorkerId] = set()
        self._died: list[WorkerDied] = []  # found dead when a request was sent
        self._poller = zmq.Poller()
        self._by_sock: dict[zmq.Socket[bytes], WorkerId] = {}
        for worker in self._configs:
            self._spawn(worker)
        for worker in self._configs:
            failure = self._ready(worker)
            if failure is not None:
                self._discard(worker)
                self.close()
                raise RuntimeError(f"{worker} did not start: {failure}")

    def _spawn(self, worker: WorkerId) -> None:
        sock = self._ctx.socket(zmq.REQ)
        sock.setsockopt(zmq.LINGER, 0)
        port = sock.bind_to_random_port("tcp://127.0.0.1")
        spawn = mp.get_context("spawn")  # the runtime must configure before its framework loads
        proc = spawn.Process(
            target=serve,
            args=(self._configs[worker], f"tcp://127.0.0.1:{port}"),
            name=f"schedocr-{worker}",
            daemon=True,
        )
        proc.start()
        self._socks[worker] = sock
        self._procs[worker] = proc
        self._poller.register(sock, zmq.POLLIN)
        self._by_sock[sock] = worker

    def _ready(self, worker: WorkerId) -> str | None:
        """Wait until the worker has configured its runtime; why it failed, or None."""
        sock = self._socks[worker]
        # a REQ socket blocks on send until its peer connects, so wait for that first
        failure = self._await_start(worker, zmq.POLLOUT)
        if failure is not None:
            return failure
        sock.send(encode(Ping()))
        failure = self._await_start(worker, zmq.POLLIN)
        if failure is not None:
            return failure
        reply = decode_reply(sock.recv())
        return None if isinstance(reply, Ready) else f"answered {reply}"

    def _await_start(self, worker: WorkerId, event: int) -> str | None:
        waited = 0
        while not self._socks[worker].poll(READY_POLL_MS, event):
            waited += READY_POLL_MS
            proc = self._procs[worker]
            if not proc.is_alive():
                return f"exited with {proc.exitcode}"
            if waited >= READY_TIMEOUT_MS:
                return "timed out"
        return None

    def restart(self, worker: WorkerId) -> bool:
        self._forget(worker)
        old = self._procs[worker]
        if old.is_alive():
            old.terminate()
        old.join(timeout=5)
        self._socks[worker].close()
        self._spawn(worker)
        failure = self._ready(worker)
        if failure is not None:
            log.error("%s could not be restarted: %s", worker, failure)
            self._discard(worker)
            return False
        return True

    def _discard(self, worker: WorkerId) -> None:
        """A worker that failed to start: gone for good, its process stopped (it may hold
        device memory) and its socket closed."""
        self._forget(worker)
        proc = self._procs[worker]
        if proc.is_alive():
            proc.terminate()
        proc.join(timeout=5)
        self._socks[worker].close()

    @property
    def workers(self) -> Sequence[WorkerId]:
        return [w for w in self._socks if not self._socks[w].closed]  # not discarded

    def send(self, worker: WorkerId, request: Request) -> None:
        if worker in self._busy:
            raise RuntimeError(f"{worker} has not answered its previous request")
        try:
            # never block: with the worker's process gone there is no peer to take it
            self._socks[worker].send(encode(request), zmq.NOBLOCK, copy=False)
        except zmq.Again:
            proc = self._procs[worker]
            proc.join(timeout=1)
            self._died.append(WorkerDied(worker, f"process gone (exit code {proc.exitcode})"))
            self._forget(worker)
            return
        self._busy.add(worker)

    def receive(self, timeout_ms: int) -> list[Result]:
        replies: list[Result] = [*self._died]
        self._died.clear()
        for sock, _ in self._poller.poll(0 if replies else timeout_ms):
            worker = self._by_sock[sock]
            reply = decode_reply(sock.recv())
            self._busy.discard(worker)
            if isinstance(reply, (Ready, Stopped)):
                continue
            if isinstance(reply, WorkerDied):
                self._forget(worker)
            replies.append(reply)
        for worker in list(self._by_sock.values()):  # busy or idle
            proc = self._procs[worker]
            if not proc.is_alive():  # died without a word (killed, segfault)
                replies.append(WorkerDied(worker, f"process exited with {proc.exitcode}"))
                self._forget(worker)
        return replies

    def close(self) -> None:
        stopping: set[WorkerId] = set()  # told to stop: given time to exit
        for worker, sock in list(self._socks.items()):
            if sock.closed or worker in self._busy or not self._procs[worker].is_alive():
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
            # a busy worker, or one that never connected, is not waited for
            proc.join(timeout=STOP_TIMEOUT_MS / 1000 if worker in stopping else 0)
            if proc.is_alive():
                log.warning("%s did not stop; terminating it", proc.name)
                proc.terminate()
                proc.join()
        for sock in self._socks.values():
            sock.close()
        self._ctx.term()

    def _forget(self, worker: WorkerId) -> None:
        self._busy.discard(worker)
        sock = self._socks[worker]
        if sock in self._by_sock:
            self._poller.unregister(sock)
            del self._by_sock[sock]
        self._procs[worker].join(timeout=5)

"""Worker pools: how the node reaches its workers.

``ProcessPool`` runs each worker in its own process behind a ZeroMQ socket (production).
``InProcessPool`` calls :class:`~schedocr.worker.worker.Worker` objects directly (tests,
debugging). The node loop sees only :class:`WorkerPool`.
"""

from __future__ import annotations

import logging
import multiprocessing as mp
from collections.abc import Sequence
from dataclasses import replace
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

    def close(self) -> None:
        pass


class ProcessPool:
    """One process per worker, each with a REQ socket on the node side."""

    def __init__(self, configs: Sequence[WorkerConfig]) -> None:
        self._ctx = zmq.Context()
        self._socks: dict[WorkerId, zmq.Socket[bytes]] = {}
        self._procs: dict[WorkerId, BaseProcess] = {}
        self._busy: set[WorkerId] = set()
        spawn = mp.get_context("spawn")  # the runtime must configure before its framework loads
        for cfg in configs:
            sock = self._ctx.socket(zmq.REQ)
            sock.setsockopt(zmq.LINGER, 0)
            port = sock.bind_to_random_port("tcp://127.0.0.1")
            proc = spawn.Process(
                target=serve,
                args=(replace(cfg, endpoint=f"tcp://127.0.0.1:{port}"),),
                name=f"schedocr-{cfg.worker_id}",
                daemon=True,
            )
            proc.start()
            self._socks[cfg.worker_id] = sock
            self._procs[cfg.worker_id] = proc
        self._poller = zmq.Poller()
        for sock in self._socks.values():
            self._poller.register(sock, zmq.POLLIN)
        self._by_sock = {sock: w for w, sock in self._socks.items()}
        self._wait_ready()

    def _wait_ready(self) -> None:
        """Every worker has configured its runtime; a worker that dies first is an error."""
        for worker, sock in self._socks.items():
            # a REQ socket blocks on send until its peer connects, so wait for that first
            self._await_start(worker, zmq.POLLOUT)
            sock.send(encode(Ping()))
            self._await_start(worker, zmq.POLLIN)
            reply = decode_reply(sock.recv())
            if not isinstance(reply, Ready):
                self.close()
                raise RuntimeError(f"{worker} failed to start: {reply}")

    def _await_start(self, worker: WorkerId, event: int) -> None:
        waited = 0
        while not self._socks[worker].poll(READY_POLL_MS, event):
            waited += READY_POLL_MS
            proc = self._procs[worker]
            if not proc.is_alive() or waited >= READY_TIMEOUT_MS:
                why = f"exited with {proc.exitcode}" if not proc.is_alive() else "timed out"
                self.close()
                raise RuntimeError(f"{worker} did not start: {why}")

    @property
    def workers(self) -> Sequence[WorkerId]:
        return list(self._socks)

    def send(self, worker: WorkerId, request: Request) -> None:
        if worker in self._busy:
            raise RuntimeError(f"{worker} has not answered its previous request")
        self._socks[worker].send(encode(request), copy=False)
        self._busy.add(worker)

    def receive(self, timeout_ms: int) -> list[Result]:
        replies: list[Result] = []
        for sock, _ in self._poller.poll(timeout_ms):
            worker = self._by_sock[sock]
            reply = decode_reply(sock.recv())
            self._busy.discard(worker)
            if isinstance(reply, (Ready, Stopped)):
                continue
            if isinstance(reply, WorkerDied):
                self._forget(worker)
            replies.append(reply)
        for worker in list(self._busy):
            proc = self._procs[worker]
            if not proc.is_alive():  # died without a word (killed, segfault)
                replies.append(WorkerDied(worker, f"process exited with {proc.exitcode}"))
                self._forget(worker)
        return replies

    def close(self) -> None:
        for worker, sock in list(self._socks.items()):
            if worker in self._busy or not self._procs[worker].is_alive():
                continue
            sock.send(encode(Stop()))
            if sock.poll(STOP_TIMEOUT_MS):
                sock.recv()
        for proc in self._procs.values():
            proc.join(timeout=STOP_TIMEOUT_MS / 1000)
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
        self._poller.unregister(sock)
        self._procs[worker].join(timeout=5)

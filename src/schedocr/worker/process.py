"""The worker process: one runtime, one :class:`Worker`, a request/reply loop.

Started by the node (``node/pool.py``) in a fresh process, so the runtime can enforce the
worker's budget before the framework is imported. Any error other than the runtime's
``OutOfMemory`` (which the worker turns into ``RunOom``) is fatal: the worker replies
``WorkerDied`` with the reason and exits.
"""

from __future__ import annotations

import importlib
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from schedocr.core.commands import WorkerDied
from schedocr.core.ids import WorkerId
from schedocr.runtime.budget import BudgetSplit

log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class WorkerConfig:
    worker_id: WorkerId
    endpoint: str  # the node's socket, e.g. tcp://127.0.0.1:5555
    catalog: Path
    budget: BudgetSplit | None
    runtime: str = "paddle"
    device_index: int = 0
    model_dir: Path = Path("models")
    plugins: Sequence[str] = ()  # extra plugin modules to import (e.g. test fakes)


def serve(cfg: WorkerConfig) -> None:
    import zmq

    from schedocr.config.loader import load_catalog
    from schedocr.plugins import load_builtin
    from schedocr.runtime.base import runtimes
    from schedocr.worker.protocol import Request, Stopped, decode_message, encode
    from schedocr.worker.worker import Worker
    from schedocr.workflow.base import workflows

    load_builtin()
    for module in cfg.plugins:
        importlib.import_module(module)
    catalog = load_catalog(cfg.catalog)
    runtime = runtimes.get(cfg.runtime)(device_index=cfg.device_index, model_dir=cfg.model_dir)
    runtime.configure(cfg.budget)
    worker = Worker(cfg.worker_id, runtime, catalog.models, workflows.get(catalog.workflow)())

    ctx = zmq.Context()
    sock = ctx.socket(zmq.REP)
    sock.setsockopt(zmq.LINGER, 1000)
    sock.connect(cfg.endpoint)
    try:
        while True:
            message = decode_message(sock.recv())
            if not isinstance(message, Request):
                sock.send(encode(Stopped()))
                return
            try:
                for page_id in message.drop:
                    worker.drop_page(page_id)
                for page_id, image in message.put.items():
                    worker.put_page(page_id, image)
                reply = worker.handle(message.command)
            except Exception as e:  # fatal: report, then exit
                log.exception("%s failed", cfg.worker_id)
                sock.send(encode(WorkerDied(cfg.worker_id, f"{type(e).__name__}: {e}")))
                raise
            sock.send(encode(reply))
    finally:
        sock.close()
        ctx.term()

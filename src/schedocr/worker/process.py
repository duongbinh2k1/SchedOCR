"""The worker process: one runtime, one :class:`Worker`, a request/reply loop.

Started by the node (``node/pool.py``) in a fresh process, so the runtime can enforce the
worker's budget before the framework is imported. The worker answers the node's first
``Ping`` only once its runtime is configured and, optionally, warmed up, so start-up is not
charged to the first jobs of a run. Any error other than the runtime's
``OutOfMemory`` (which the worker turns into ``RunOom`` or ``LoadOom``) is fatal: the worker
replies ``WorkerDied`` with the reason and exits. A command that hangs ends the process
without a reply (``timeouts.BATCH_S``, ``LOAD_S``), which the node sees as a crash.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from schedocr import timeouts
from schedocr.config import defaults
from schedocr.core.commands import Load, WorkerDied
from schedocr.core.ids import WorkerId
from schedocr.core.kinds import ModelKey
from schedocr.lifecycle import start_child, time_limit
from schedocr.runtime.budget import BudgetSplit

log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class WorkerConfig:
    worker_id: WorkerId
    catalog: Path
    budget: BudgetSplit | None
    device_index: int = 0
    model_dir: Path = defaults.MODEL_DIR
    plugins: Sequence[str] = ()  # extra plugin modules to import (e.g. another runtime)
    warm_up: ModelKey | None = None  # loaded and unloaded once before the worker is ready
    batch_timeout_s: float = timeouts.BATCH_S
    load_timeout_s: float = timeouts.LOAD_S


def serve(cfg: WorkerConfig, endpoint: str) -> None:
    """Answer the node at ``endpoint`` (an ipc:// socket in a private directory) until
    told to stop."""
    import zmq

    from schedocr.config.loader import load_catalog
    from schedocr.models.base import runtime_of
    from schedocr.plugins import load_plugins
    from schedocr.runtime.base import runtimes
    from schedocr.worker.protocol import Ping, Ready, Stop, decode_message, encode
    from schedocr.worker.worker import Worker
    from schedocr.workflow.base import workflows

    start_child()
    load_plugins(cfg.plugins)
    catalog = load_catalog(cfg.catalog)
    make_runtime = runtimes.get(runtime_of(catalog))
    runtime = make_runtime(device_index=cfg.device_index, model_dir=cfg.model_dir)
    runtime.configure(cfg.budget)
    worker = Worker(cfg.worker_id, runtime, catalog.models, workflows.get(catalog.workflow)())
    if cfg.warm_up is not None:
        worker.warm_up(cfg.warm_up)

    ctx = zmq.Context()
    sock = ctx.socket(zmq.REP)
    sock.setsockopt(zmq.LINGER, 1000)
    sock.connect(endpoint)
    try:
        while True:
            message = decode_message(sock.recv())
            if isinstance(message, Ping):
                sock.send(encode(Ready()))
                continue
            if isinstance(message, Stop):
                return
            try:
                for page_id in message.drop:
                    worker.drop_page(page_id)
                for page_id, image in message.put.items():
                    worker.put_page(page_id, image)
                loads = isinstance(message.command, Load)
                with time_limit(cfg.load_timeout_s if loads else cfg.batch_timeout_s):
                    reply = worker.handle(message.command)
            except Exception as e:  # fatal: report, then exit
                log.exception("%s failed", cfg.worker_id)
                sock.send(encode(WorkerDied(cfg.worker_id, f"{type(e).__name__}: {e}")))
                raise
            sock.send(encode(reply))
    finally:
        sock.close()
        ctx.term()

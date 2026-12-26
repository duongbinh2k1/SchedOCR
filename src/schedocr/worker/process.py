"""The worker process: one runtime, one :class:`Worker`, a request/reply loop.

Started by the node (``node/pool.py``) in a fresh process, so the runtime can enforce the
worker's budget before the framework is imported. The worker answers the node's first
``Ping`` only once its runtime is configured and, optionally, warmed up, so start-up is not
charged to the first jobs of a run. Any error other than the runtime's
``OutOfMemory`` (which the worker turns into ``RunOom`` or ``LoadOom``) is fatal: the worker
replies ``WorkerDied`` with the reason and exits. A command that hangs ends the process
without a reply (``COMMAND_TIMEOUT_S``, ``LOAD_TIMEOUT_S``), which the node sees as a crash.
"""

from __future__ import annotations

import importlib
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from schedocr.config import defaults
from schedocr.core.commands import Load, WorkerDied
from schedocr.core.ids import WorkerId
from schedocr.core.kinds import ModelKey
from schedocr.lifecycle import start_child, time_limit
from schedocr.runtime.budget import BudgetSplit

log = logging.getLogger(__name__)

# for one batch or eviction: the longest batch of E0-E3 took 37 s
COMMAND_TIMEOUT_S = 600.0
# for one load: seconds, but the first load of a model whose weights are not there yet
# downloads them. Short enough that a load that hangs every time uses up the worker's
# restarts (node/loop.py: MAX_RESTARTS within RESTART_WINDOW_NS) instead of going on forever
LOAD_TIMEOUT_S = 900.0


@dataclass(frozen=True, slots=True)
class WorkerConfig:
    worker_id: WorkerId
    catalog: Path
    budget: BudgetSplit | None
    runtime: str = "paddle"
    device_index: int = 0
    model_dir: Path = defaults.MODEL_DIR
    plugins: Sequence[str] = ()  # extra plugin modules to import (e.g. test fakes)
    warm_up: ModelKey | None = None  # loaded and unloaded once before the worker is ready
    command_timeout_s: float = COMMAND_TIMEOUT_S
    load_timeout_s: float = LOAD_TIMEOUT_S


def serve(cfg: WorkerConfig, endpoint: str) -> None:
    """Answer the node at ``endpoint`` (an ipc:// socket in a private directory) until
    told to stop."""
    import zmq

    from schedocr.config.loader import load_catalog
    from schedocr.plugins import load_builtin
    from schedocr.runtime.base import runtimes
    from schedocr.worker.protocol import Ping, Ready, Stop, Stopped, decode_message, encode
    from schedocr.worker.worker import Worker
    from schedocr.workflow.base import workflows

    start_child()
    load_builtin()
    for module in cfg.plugins:
        importlib.import_module(module)
    catalog = load_catalog(cfg.catalog)
    runtime = runtimes.get(cfg.runtime)(device_index=cfg.device_index, model_dir=cfg.model_dir)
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
                sock.send(encode(Stopped()))
                return
            try:
                for page_id in message.drop:
                    worker.drop_page(page_id)
                for page_id, image in message.put.items():
                    worker.put_page(page_id, image)
                loads = isinstance(message.command, Load)
                with time_limit(cfg.load_timeout_s if loads else cfg.command_timeout_s):
                    reply = worker.handle(message.command)
            except Exception as e:  # fatal: report, then exit
                log.exception("%s failed", cfg.worker_id)
                sock.send(encode(WorkerDied(cfg.worker_id, f"{type(e).__name__}: {e}")))
                raise
            sock.send(encode(reply))
    finally:
        sock.close()
        ctx.term()

"""A running node from its configuration, for ``parse``, ``serve`` and the bench."""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from pathlib import Path

from schedocr.config import defaults
from schedocr.config.loader import Catalog, load_catalog, load_profiles
from schedocr.core.contracts import Image
from schedocr.core.ids import WorkerId
from schedocr.core.jobs import Page
from schedocr.core.profile import ProfileSet
from schedocr.models.base import runtime_of
from schedocr.node.assembly import ProcessAssembly
from schedocr.node.images import PageImages
from schedocr.node.loop import Node
from schedocr.node.pool import ProcessPool
from schedocr.node.sinks import NodeSink
from schedocr.node.sources import JobSource
from schedocr.planner.planner import Planner, WorkerSpec
from schedocr.planner.policies import BASELINES, make_policies
from schedocr.plugins import load_plugins
from schedocr.runtime.budget import BudgetSplit, outside_allocator
from schedocr.runtime.device import gpu_label
from schedocr.worker.process import WorkerConfig
from schedocr.workflow.base import workflows

log = logging.getLogger(__name__)

# The planner's full set of policies (04 §4.3).
DEFAULT_POLICY = "P"


@dataclass(frozen=True, slots=True)
class NodeConfig:
    catalog: Path
    profile: Path
    budget_bytes: int  # per worker
    workers: int = 1
    # policy switches, see planner/policies.py
    switches: Mapping[str, str] = field(default_factory=lambda: dict(BASELINES[DEFAULT_POLICY]))
    assembly_processes: int = 2
    device_index: int = 0
    model_dir: Path = defaults.MODEL_DIR
    plugins: tuple[str, ...] = ()  # modules to import besides the built-in ones


def make_planner(
    catalog: Catalog,
    profiles: ProfileSet,
    workers: Sequence[WorkerId],
    budget_bytes: int,
    overhead_bytes: int,
    switches: Mapping[str, str],
) -> Planner:
    """``overhead_bytes`` of each worker's ``budget_bytes`` lie outside its allocator."""
    return Planner(
        workflows.get(catalog.workflow)(),
        profiles,
        catalog.use,
        [WorkerSpec(w, budget_bytes, overhead_bytes) for w in workers],
        make_policies(profiles, **switches),
    )


class RunningNode:
    """A started, warmed-up node, which serves once."""

    def __init__(
        self,
        catalog: Catalog,
        profiles: ProfileSet,
        budget: BudgetSplit,
        node: Node,
        workers: Sequence[WorkerId] = (),
        gpu: str | None = None,
    ):
        self.catalog = catalog
        self.profiles = profiles
        self.budget = budget
        self.workers = tuple(workers)
        self.gpu = gpu
        self._node: Node | None = node

    def serve(
        self, source: JobSource, sinks: Sequence[NodeSink], start_ns: int | None = None
    ) -> None:
        """Serve until the source is finished; ``start_ns`` is on ``time.monotonic_ns``."""
        node, self._node = self._node, None
        if node is None:
            raise RuntimeError("a node serves once; start another")
        node.serve(source, sinks, start_ns)


@contextmanager
def start_node(cfg: NodeConfig, read: Callable[[Page], Image]) -> Iterator[RunningNode]:
    """Start the node's processes and wait until they are warm, before the run's clock starts.
    ``read`` gives a page's image and is called in several threads."""
    # find configuration errors before any process starts
    load_plugins(cfg.plugins)
    catalog = load_catalog(cfg.catalog)
    runtime_of(catalog)
    profiles = load_profiles(cfg.profile)
    gpu = gpu_label(cfg.device_index)
    if gpu is not None and gpu != profiles.gpu:
        log.warning(
            "%s was measured on %s, but this GPU is %s: batches may run out of memory or be "
            "smaller than they could, and times are misjudged; run `schedocr profile`",
            cfg.profile, profiles.gpu, gpu,
        )  # fmt: skip
    worker_ids = [WorkerId(f"w{i}") for i in range(cfg.workers)]
    # the planner counts exactly what each worker's allocator limit leaves out
    overhead = outside_allocator(profiles.context_bytes)
    planner = make_planner(catalog, profiles, worker_ids, cfg.budget_bytes, overhead, cfg.switches)
    budget = BudgetSplit(cfg.budget_bytes, overhead)
    configs = [
        WorkerConfig(
            w,
            cfg.catalog.resolve(),
            budget,
            device_index=cfg.device_index,
            model_dir=cfg.model_dir.resolve(),
            plugins=cfg.plugins,
            warm_up=next(iter(catalog.use.values())),
        )
        for w in worker_ids
    ]
    with ExitStack() as stack:
        pool = ProcessPool(configs)  # returns once every worker has warmed up
        stack.callback(pool.close)
        assembly = ProcessAssembly(catalog.workflow, cfg.assembly_processes, cfg.plugins)
        stack.callback(assembly.close)
        images = PageImages(read)
        stack.callback(images.close)
        assembly.warm_up()
        node = Node(planner, pool, images, assembly)
        yield RunningNode(catalog, profiles, budget, node, worker_ids, gpu)

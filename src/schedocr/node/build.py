"""A running node from its configuration: what ``parse``, ``serve`` and the bench all start.

``start_node`` loads the catalog and profile, builds the planner, starts the worker and
assembly processes and waits until both are warm, so a run's clock starts on a ready node.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from pathlib import Path

from schedocr.config import defaults
from schedocr.config.loader import Catalog, load_catalog, load_profiles
from schedocr.core.contracts import Image
from schedocr.core.errors import ConfigError
from schedocr.core.ids import WorkerId
from schedocr.core.jobs import Page
from schedocr.core.profile import ProfileSet
from schedocr.core.units import gib_to_bytes
from schedocr.node.assembly import ProcessAssembly
from schedocr.node.images import PageImages
from schedocr.node.loop import Node
from schedocr.node.pool import ProcessPool
from schedocr.node.sinks import NodeSink
from schedocr.node.sources import JobSource
from schedocr.planner.planner import Planner, WorkerSpec
from schedocr.planner.policies import BASELINES, make_policies, resolve_switches
from schedocr.plugins import load_builtin
from schedocr.runtime.budget import BudgetSplit, outside_allocator
from schedocr.worker.process import WorkerConfig
from schedocr.workflow.base import workflows

# The policies a node runs with unless told otherwise: the planner's full set (04 §4.3).
DEFAULT_POLICY = "P"


@dataclass(frozen=True, slots=True)
class NodeConfig:
    catalog: Path
    profile: Path
    budget_bytes: int  # per worker
    workers: int = 1
    # policy switches (planner/policies.py), e.g. a baseline's
    switches: Mapping[str, str] = field(default_factory=lambda: dict(BASELINES[DEFAULT_POLICY]))
    assembly_processes: int = 2
    device_index: int = 0
    model_dir: Path = defaults.MODEL_DIR
    runtime: str = "paddle"
    plugins: tuple[str, ...] = ()  # extra plugin modules for workers and assembly (tests)

    @classmethod
    def from_policy(
        cls,
        policy: str,
        overrides: Sequence[str] = (),
        *,
        catalog: Path,
        profile: Path,
        budget_gib: float,
        workers: int = 1,
        assembly_processes: int = 2,
        device_index: int = 0,
        model_dir: Path = defaults.MODEL_DIR,
        runtime: str = "paddle",
        plugins: Sequence[str] = (),
    ) -> NodeConfig:
        """The configuration both command lines build: a preset's switches with
        ``switch=value`` overrides (ValueError if either is unknown), a budget in GiB."""
        return cls(
            catalog=catalog,
            profile=profile,
            budget_bytes=gib_to_bytes(budget_gib),
            workers=workers,
            switches=resolve_switches(policy, overrides),
            assembly_processes=assembly_processes,
            device_index=device_index,
            model_dir=model_dir,
            runtime=runtime,
            plugins=tuple(plugins),
        )


def make_planner(
    catalog: Catalog,
    profiles: ProfileSet,
    workers: Sequence[WorkerId],
    budget_bytes: int,
    overhead_bytes: int,
    switches: Mapping[str, str],
) -> Planner:
    """The planner of a node whose workers each hold ``budget_bytes``, of which
    ``overhead_bytes`` lie outside the allocator."""
    return Planner(
        workflows.get(catalog.workflow)(),
        profiles,
        catalog.use,
        [WorkerSpec(w, budget_bytes, overhead_bytes) for w in workers],
        make_policies(profiles, **switches),
    )


class RunningNode:
    """A started, warmed-up node. ``serve`` runs it once, until its job source is finished."""

    def __init__(
        self,
        catalog: Catalog,
        profiles: ProfileSet,
        budget: BudgetSplit,
        node: Node,
        workers: Sequence[WorkerId] = (),
    ):
        self.catalog = catalog
        self.profiles = profiles
        self.budget = budget  # each worker's, as applied
        self.workers = tuple(workers)
        self._node: Node | None = node

    def serve(
        self, source: JobSource, sinks: Sequence[NodeSink], start_ns: int | None = None
    ) -> None:
        """Until the source is finished; ``start_ns`` on ``time.monotonic_ns`` (default: now)."""
        node, self._node = self._node, None
        if node is None:
            raise RuntimeError("a node serves once; start another")
        node.serve(source, sinks, start_ns)


@contextmanager
def start_node(cfg: NodeConfig, read: Callable[[Page], Image]) -> Iterator[RunningNode]:
    """Start the node's processes; ``read`` gives a page's image (it runs in threads)."""
    load_builtin()
    for module in cfg.plugins:
        importlib.import_module(module)
    catalog = load_catalog(cfg.catalog)
    for key in catalog.use.values():  # a node's workers all run one runtime
        if (needs := catalog.models[key].runtime) != cfg.runtime:
            raise ConfigError(f"{key} needs runtime {needs}, not {cfg.runtime}")
    profiles = load_profiles(cfg.profile)
    worker_ids = [WorkerId(f"w{i}") for i in range(cfg.workers)]
    # the planner accounts for exactly what each worker's allocator limit leaves out
    overhead = outside_allocator(profiles.context_bytes)
    # checks every budget against the models before any process starts
    planner = make_planner(catalog, profiles, worker_ids, cfg.budget_bytes, overhead, cfg.switches)
    budget = BudgetSplit(cfg.budget_bytes, overhead)
    configs = [
        WorkerConfig(
            w,
            cfg.catalog.resolve(),
            budget,
            runtime=cfg.runtime,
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
        yield RunningNode(catalog, profiles, budget, node, worker_ids)

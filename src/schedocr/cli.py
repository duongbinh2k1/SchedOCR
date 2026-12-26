"""The product command line (``schedocr``)."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import typer

if TYPE_CHECKING:
    from schedocr.node.build import NodeConfig

from schedocr import __version__
from schedocr.config import defaults
from schedocr.core.jobs import DEFAULT_SLO, Slo
from schedocr.core.units import MIB, NS_PER_S, gib_to_bytes

app = typer.Typer(no_args_is_help=True, add_completion=False)


@app.callback()
def main() -> None:
    """SchedOCR command line."""


@app.command()
def version() -> None:
    """Print the package version."""
    typer.echo(__version__)


@app.command("env-check")
def env_check(device: int = 0) -> None:
    """Fail unless the GPU is free of other work."""
    from schedocr.runtime.checks import BUSY_BYTES, gpu_state

    state = gpu_state(device)
    typer.echo(
        f"GPU {device}: {state.used_bytes // MIB} MiB used (+{state.reserved_bytes // MIB} MiB "
        f"reserved by the driver) of {state.total_bytes // MIB} MiB "
        f"(busy above {BUSY_BYTES // MIB} MiB)"
    )
    if not state.free_for_experiments:
        typer.echo("FAIL: another process is using the GPU", err=True)
        raise typer.Exit(1)
    typer.echo("PASS")


@app.command("check-budget")
def check_budget(
    budget_gib: Annotated[float, typer.Option(help="Worker budget to verify.")] = 4.0,
    profile: Annotated[
        Path, typer.Option(help="The profile whose fixed cost the workers' limit leaves out.")
    ] = defaults.PROFILE,
    device: int = 0,
) -> None:
    """Fill a worker's allocator, limited as `serve` limits it, until it refuses; fail
    unless it stopped within the budget."""
    from schedocr.config.loader import load_profiles
    from schedocr.runtime.budget import outside_allocator
    from schedocr.runtime.checks import check_budget as run_check

    outside = outside_allocator(load_profiles(profile).context_bytes)
    result = run_check(gib_to_bytes(budget_gib), outside, device)
    refused = (
        "never" if result.refused_at_bytes is None else f"{result.refused_at_bytes // MIB} MiB"
    )
    typer.echo(
        f"budget {result.budget_bytes // MIB} MiB, "
        f"allocator limit {result.limit_bytes // MIB} MiB: "
        f"refused at {refused} (at the limit: {result.refused_at_limit}), "
        f"worker peak {result.worker_peak_bytes // MIB} MiB "
        f"(within budget: {result.within_budget}), device peak "
        f"{result.device_peak_bytes // MIB} of {result.device_total_bytes // MIB} MiB "
        f"(headroom kept: {result.headroom_kept})"
    )
    if not result.ok:
        typer.echo("FAIL", err=True)
        raise typer.Exit(1)
    typer.echo("PASS")


@app.command()
def profile(
    out: Annotated[Path, typer.Argument(help="Profile YAML to write.")],
    pages: Annotated[Path, typer.Option(help="Page images to take model inputs from.")],
    catalog: Path = defaults.CATALOG,
    gpu: Annotated[
        str | None, typer.Option(help="The GPU's name in the profile (default: as NVML has it).")
    ] = None,
    min_pages: Annotated[int, typer.Option(help="Pages to take inputs from, at least.")] = 30,
    min_per_kind: Annotated[int, typer.Option(help="Inputs per kind, at least.")] = 24,
    kind: Annotated[list[str] | None, typer.Option(help="Only these kinds.")] = None,
    seed: int = 0,
    device: int = 0,
    model_dir: Path = defaults.MODEL_DIR,
    plugin: Annotated[list[str] | None, typer.Option(hidden=True)] = None,
    context_only: Annotated[
        bool, typer.Option(help="Only re-measure the worker's fixed cost of an existing profile.")
    ] = False,
) -> None:
    """Measure every model the catalog uses and write a profile (with --kind: measure those
    kinds again and update them in the existing profile)."""
    from schedocr.core.kinds import TaskKind
    from schedocr.logs import log_to
    from schedocr.processes import in_new_process
    from schedocr.profiling.session import (
        SessionConfig,
        check_context_target,
        measure_context,
        run_session,
        set_context,
    )
    from schedocr.runtime.device import gpu_label

    try:
        kinds = tuple(dict.fromkeys(TaskKind(k) for k in kind or ()))
    except ValueError as e:
        known = ", ".join(k.value for k in TaskKind)
        raise typer.BadParameter(f"{e} (known: {known})", param_hint="--kind") from None
    if context_only:
        check_context_target(out)  # before any GPU work
    if (gpu := gpu or gpu_label(device)) is None:
        raise typer.BadParameter("NVML does not name the GPU: give its name", param_hint="--gpu")
    log_to()
    cfg = SessionConfig(
        catalog=catalog,
        pages=pages,
        out=out,
        gpu=gpu,
        min_pages=min_pages,
        min_per_kind=min_per_kind,
        seed=seed,
        device_index=device,
        model_dir=model_dir,
        plugins=tuple(plugin or ()),
        kinds=kinds,
    )
    if context_only:
        context = in_new_process(measure_context, cfg)
        set_context(out, context)
        typer.echo(f"{out}: context {context / 2**20:.0f} MiB")
        return
    for r in in_new_process(run_session, cfg):
        typer.echo(
            f"{r.model}: {len(r.samples)} batches ({r.ooms} OOM); median error of the fit: "
            f"activation {r.activation.rel_err:.1%}, run time {r.run_time.rel_err:.1%}"
        )
    typer.echo(f"wrote {out}")


# Options shared by parse and serve: what node to start.
Budget = Annotated[float, typer.Option(help="VRAM budget per worker, GiB.")]
Workers = Annotated[int, typer.Option(min=1, help="GPU worker processes, each with the budget.")]
Policy = Annotated[str, typer.Option(help="Policy preset: P (default), B1 or B0.")]
Overrides = Annotated[
    list[str] | None, typer.Option("--set", help="Override one policy switch: switch=value.")
]


def _new_output(out: Path | None) -> Path | None:
    """Say at once, not after the models are loaded, that ``DocumentWriter`` will refuse it."""
    from schedocr.node.output import INDEX

    if out is not None and (out / INDEX).exists():
        raise typer.BadParameter(f"{out} was used before (it has a {INDEX}): name another folder")
    return out


def _node_config(
    *,
    catalog: Path,
    profile: Path,
    budget_gib: float,
    workers: int,
    policy: str,
    overrides: list[str] | None,
    assembly_processes: int,
    device: int,
    model_dir: Path,
    plugins: list[str] | None,
) -> NodeConfig:
    """What the options of ``parse`` and ``serve`` ask for."""
    from schedocr.node.build import NodeConfig
    from schedocr.planner.policies import resolve_switches

    try:
        switches = resolve_switches(policy, overrides or ())
    except ValueError as e:
        raise typer.BadParameter(str(e)) from None
    return NodeConfig(
        catalog=catalog,
        profile=profile,
        budget_bytes=gib_to_bytes(budget_gib),
        workers=workers,
        switches=switches,
        assembly_processes=assembly_processes,
        device_index=device,
        model_dir=model_dir,
        plugins=tuple(plugins or ()),
    )


@app.command()
def parse(
    files: Annotated[list[Path], typer.Argument(help="PDFs and page images, one job each.")],
    out: Annotated[
        Path,
        typer.Option(
            help="A new folder, for pages/<job>/*.md and documents.jsonl.", callback=_new_output
        ),
    ],
    budget_gib: Budget = 4.0,
    workers: Workers = 1,
    policy: Policy = "P",
    set_: Overrides = None,
    catalog: Path = defaults.CATALOG,
    profile: Path = defaults.PROFILE,
    events: Annotated[bool, typer.Option(help="Also write the event log.")] = False,
    assembly_processes: int = 2,
    device: int = 0,
    model_dir: Path = defaults.MODEL_DIR,
    plugin: Annotated[list[str] | None, typer.Option(hidden=True)] = None,
) -> None:
    """Parse documents into Markdown, then exit (1 if any document failed)."""
    from contextlib import ExitStack, closing

    from schedocr.core.ids import JobId, PageId
    from schedocr.core.jobs import Job, Page
    from schedocr.eventlog import EventLog
    from schedocr.logs import log_to
    from schedocr.node.build import start_node
    from schedocr.node.output import DocumentWriter, file_name
    from schedocr.node.sinks import Failures, LogSink, NodeSink
    from schedocr.node.sources import Arrival, ScheduledJobs
    from schedocr.pages import PageReader, PageRef

    log_to()
    cfg = _node_config(
        catalog=catalog,
        profile=profile,
        budget_gib=budget_gib,
        workers=workers,
        policy=policy,
        overrides=set_,
        assembly_processes=assembly_processes,
        device=device,
        model_dir=model_dir,
        plugins=plugin,
    )
    with ExitStack() as stack:
        reader = stack.enter_context(closing(PageReader()))
        arrivals = []
        refs: dict[PageId, PageRef] = {}
        for n, path in enumerate(files):
            job_id = JobId(file_name(f"{n}-{path.stem}"))  # its folder's name
            pages = []
            for i, info in enumerate(reader.describe(path)):
                page = Page(PageId(f"{job_id}-p{i}"), job_id, i, info.width, info.height)
                refs[page.page_id] = info.ref
                pages.append(page)
            # in the order given: FIFO keeps jobs whole, not interleaved page by page
            arrivals.append(Arrival(0, Job.arrive(job_id, tuple(pages), n)))
        out.mkdir(parents=True, exist_ok=True)
        node = stack.enter_context(start_node(cfg, lambda page: reader.render(refs[page.page_id])))
        failures = Failures()
        sinks: list[NodeSink] = [
            stack.enter_context(DocumentWriter(out, lambda page: refs[page.page_id])),
            failures,
        ]
        if events:
            sinks.append(LogSink(stack.enter_context(EventLog(out / "events.jsonl", "parse"))))
        node.serve(ScheduledJobs(arrivals), sinks)
    for job, reason in failures.reasons.items():
        typer.echo(f"{job} failed: {reason}", err=True)
    typer.echo(f"{len(files) - len(failures.reasons)} of {len(files)} documents in {out}")
    if failures.reasons:
        raise typer.Exit(1)


@app.command()
def serve(
    host: str = "127.0.0.1",
    port: int = 8000,
    budget_gib: Budget = 4.0,
    workers: Workers = 1,
    policy: Policy = "P",
    set_: Overrides = None,
    catalog: Path = defaults.CATALOG,
    profile: Path = defaults.PROFILE,
    out: Annotated[
        Path | None,
        typer.Option(help="Also write documents to this new folder.", callback=_new_output),
    ] = None,
    events: Annotated[
        Path | None, typer.Option(help="Also write the event log here (replacing an old one).")
    ] = None,
    spool: Annotated[Path | None, typer.Option(help="Where to keep uploaded files.")] = None,
    keep_files_gib: Annotated[
        float, typer.Option(help="Files of done jobs kept to look at their pages, in GiB.")
    ] = 2.0,
    run_id: str = "serve",
    assembly_processes: int = 2,
    device: int = 0,
    model_dir: Path = defaults.MODEL_DIR,
    plugin: Annotated[list[str] | None, typer.Option(hidden=True)] = None,
    exit_with_parent: Annotated[
        bool, typer.Option(help="Exit when the process that started this one is gone.")
    ] = False,
    slo_base_s: Annotated[
        float, typer.Option(help="A job's deadline: arrival + this + --slo-per-page-s x pages.")
    ] = DEFAULT_SLO.base_ns / NS_PER_S,
    slo_per_page_s: Annotated[
        float, typer.Option(help="Deadline allowance per page.")
    ] = DEFAULT_SLO.per_page_ns / NS_PER_S,
) -> None:
    """Serve parsing jobs over HTTP until interrupted (see server/app.py for the API)."""
    import math

    from schedocr.lifecycle import exit_with_parent as watch_parent
    from schedocr.server.log import setup_logging
    from schedocr.server.run import ServeConfig
    from schedocr.server.run import serve as run_server

    if exit_with_parent:
        watch_parent()

    setup_logging()
    node = _node_config(
        catalog=catalog,
        profile=profile,
        budget_gib=budget_gib,
        workers=workers,
        policy=policy,
        overrides=set_,
        assembly_processes=assembly_processes,
        device=device,
        model_dir=model_dir,
        plugins=plugin,
    )
    if not (0 <= slo_base_s < math.inf and 0 < slo_per_page_s < math.inf):
        raise typer.BadParameter("--slo-base-s must be >= 0 and --slo-per-page-s > 0, finite")
    if not 0 <= keep_files_gib < math.inf:
        raise typer.BadParameter("--keep-files-gib must be >= 0, finite")
    slo = Slo(round(slo_base_s * NS_PER_S), round(slo_per_page_s * NS_PER_S))
    run_server(
        ServeConfig(
            node,
            host,
            port,
            slo=slo,
            spool=spool,
            keep_files_bytes=gib_to_bytes(keep_files_gib),
            out=out,
            events=events,
            run_id=run_id,
        )
    )


if __name__ == "__main__":
    app()

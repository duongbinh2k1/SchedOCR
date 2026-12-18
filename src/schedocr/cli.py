"""The product command line (``schedocr``)."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from schedocr import __version__
from schedocr.core.units import MIB, gib_to_bytes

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
    context_mib: Annotated[int, typer.Option(help="Device memory outside the allocator.")] = 230,
    device: int = 0,
) -> None:
    """Fill a worker's allocator until it refuses; fail unless it stopped within the budget."""
    from schedocr.runtime.checks import check_budget as run_check

    result = run_check(gib_to_bytes(budget_gib), context_mib * MIB, device)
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
    catalog: Path = Path("configs/models.yaml"),
    gpu: Annotated[str, typer.Option(help="Recorded in the profile.")] = "RTX 5060 Ti 16GB",
    min_pages: Annotated[int, typer.Option(help="Pages to take inputs from, at least.")] = 30,
    min_per_kind: Annotated[int, typer.Option(help="Inputs per kind, at least.")] = 24,
    kind: Annotated[list[str] | None, typer.Option(help="Only these kinds.")] = None,
    seed: int = 0,
    device: int = 0,
    context_only: Annotated[
        bool, typer.Option(help="Only re-measure the worker's fixed cost of an existing profile.")
    ] = False,
) -> None:
    """Measure every model the catalog uses and write a profile."""
    import logging
    import multiprocessing as mp

    from schedocr.core.kinds import TaskKind
    from schedocr.profiling.session import (
        SessionConfig,
        measure_context,
        run_session,
        set_context,
    )

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cfg = SessionConfig(
        catalog=catalog,
        pages=pages,
        out=out,
        gpu=gpu,
        min_pages=min_pages,
        min_per_kind=min_per_kind,
        seed=seed,
        device_index=device,
        kinds=tuple(TaskKind(k) for k in kind or ()),
    )
    pool = mp.get_context("spawn").Pool(1)  # the runtime must be configured before Paddle loads
    if context_only:
        try:
            context = pool.apply(measure_context, (cfg,))
        finally:
            pool.close()
            pool.join()
        set_context(out, context)
        typer.echo(f"{out}: context {context / 2**20:.0f} MiB")
        return
    try:
        reports = pool.apply(run_session, (cfg,))
    finally:
        pool.close()
        pool.join()
    for r in reports:
        typer.echo(
            f"{r.model}: {len(r.samples)} batches ({r.ooms} OOM); median error of the fit: "
            f"activation {r.activation.rel_err:.1%}, run time {r.run_time.rel_err:.1%}"
        )
    typer.echo(f"wrote {out}")


DEFAULT_CATALOG = Path("configs/models.yaml")
DEFAULT_PROFILE = Path("configs/profiles/rtx5060ti_20261216.yaml")


@app.command()
def parse(
    files: Annotated[list[Path], typer.Argument(help="PDFs and page images, one job each.")],
    out: Annotated[Path, typer.Option(help="Where pages/*.md and documents.jsonl go.")],
    budget_gib: Annotated[float, typer.Option(help="VRAM budget per worker.")] = 4.0,
    workers: int = 1,
    catalog: Path = DEFAULT_CATALOG,
    profile: Path = DEFAULT_PROFILE,
    events: Annotated[bool, typer.Option(help="Also write the event log.")] = False,
    device: int = 0,
    model_dir: Path = Path("models"),
) -> None:
    """Parse documents into Markdown with the scheduler's default policies."""
    import logging
    from contextlib import ExitStack

    from schedocr.core.ids import JobId, PageId
    from schedocr.core.jobs import Job, Page
    from schedocr.eventlog import EventLog
    from schedocr.node.build import NodeConfig, start_node
    from schedocr.node.output import DocumentWriter
    from schedocr.node.render import PageRef, describe, render
    from schedocr.node.sinks import LogSink, NodeSink
    from schedocr.node.sources import Arrival, ScheduledJobs

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    arrivals = []
    refs: dict[PageId, PageRef] = {}
    for n, path in enumerate(files):
        job_id = JobId(f"{n}-{path.stem}")
        pages = []
        for i, info in enumerate(describe(path)):
            page = Page(PageId(f"{job_id}-p{i}"), job_id, i, info.width, info.height)
            refs[page.page_id] = info.ref
            pages.append(page)
        arrivals.append(Arrival(0, Job.arrive(job_id, tuple(pages), 0)))
    cfg = NodeConfig(
        catalog=catalog,
        profile=profile,
        budget_bytes=gib_to_bytes(budget_gib),
        workers=workers,
        device_index=device,
        model_dir=model_dir,
    )
    out.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        node = stack.enter_context(start_node(cfg, lambda page: render(refs[page.page_id])))
        sinks: list[NodeSink] = [stack.enter_context(DocumentWriter(out, refs))]
        if events:
            sinks.append(LogSink(stack.enter_context(EventLog(out / "events.jsonl", "parse"))))
        node.serve(ScheduledJobs(arrivals), sinks)
    typer.echo(f"{len(refs)} pages of {len(files)} documents in {out}")


def _switches(policy: str, overrides: list[str] | None) -> dict[str, str]:
    """A policy preset's switches, with ``--set switch=value`` overrides."""
    from schedocr.planner.policies import BASELINES, SWITCHES

    if policy not in BASELINES:
        raise typer.BadParameter(f"unknown policy {policy} (known: {', '.join(BASELINES)})")
    switches = dict(BASELINES[policy])
    for item in overrides or []:
        switch, _, value = item.partition("=")
        if switch not in SWITCHES or not value:
            raise typer.BadParameter(f"--set {item}: expected one of {', '.join(SWITCHES)}=value")
        switches[switch] = value
    return switches


@app.command()
def serve(
    host: str = "127.0.0.1",
    port: int = 8000,
    budget_gib: Annotated[float, typer.Option(help="VRAM budget per worker.")] = 4.0,
    workers: int = 1,
    policy: Annotated[str, typer.Option(help="Policy preset: P (default), B1 or B0.")] = "P",
    set_: Annotated[
        list[str] | None,
        typer.Option("--set", help="Override one policy switch: switch=value."),
    ] = None,
    catalog: Path = DEFAULT_CATALOG,
    profile: Path = DEFAULT_PROFILE,
    out: Annotated[Path | None, typer.Option(help="Also write documents here.")] = None,
    events: Annotated[Path | None, typer.Option(help="Also write the event log here.")] = None,
    spool: Annotated[Path | None, typer.Option(help="Uploaded files (default: temp).")] = None,
    run_id: str = "serve",
    assembly_processes: int = 2,
    device: int = 0,
    model_dir: Path = Path("models"),
    runtime: Annotated[str, typer.Option(hidden=True)] = "paddle",
    plugin: Annotated[list[str] | None, typer.Option(hidden=True)] = None,
) -> None:
    """Serve parsing jobs over HTTP until interrupted (see server/app.py for the API)."""
    import logging

    from schedocr.node.build import NodeConfig
    from schedocr.server.run import ServeConfig
    from schedocr.server.run import serve as run_server

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    node = NodeConfig(
        catalog=catalog,
        profile=profile,
        budget_bytes=gib_to_bytes(budget_gib),
        workers=workers,
        switches=_switches(policy, set_),
        assembly_processes=assembly_processes,
        device_index=device,
        model_dir=model_dir,
        runtime=runtime,
        plugins=tuple(plugin or ()),
    )
    run_server(ServeConfig(node, host, port, spool=spool, out=out, events=events, run_id=run_id))


if __name__ == "__main__":
    app()

"""Command-line entry points."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import typer

if TYPE_CHECKING:
    from schedocr.bench.replay import RunConfig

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
    pages: Annotated[Path, typer.Option(help="Page images.")] = Path("data/omnidocbench/images"),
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
    from schedocr.profiling.session import SessionConfig, measure_context, run_session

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
        _set_context(out, context)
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


def _set_context(profile: Path, context: int) -> None:
    """Replace a profile's ``context_bytes``, keeping everything else."""
    from schedocr.config.loader import load_profiles, save_profiles
    from schedocr.core.profile import ProfileSet

    profiles = load_profiles(profile)
    source = yaml_source(profile) + f"; context re-measured after every model ran ({context} B)"
    save_profiles(ProfileSet(profiles.gpu, context, list(profiles)), profile, source)


DATASET = Path("data/omnidocbench")


@app.command()
def trace(
    out: Annotated[Path, typer.Argument(help="Trace file to write (JSONL).")],
    jobs: Annotated[int, typer.Option(help="Jobs (Poisson traces).")] = 30,
    pages_per_s: Annotated[float, typer.Option(help="Offered load, pages per second.")] = 0.25,
    mix: Annotated[str, typer.Option(help="mixed, text or formula.")] = "mixed",
    each_page_once: Annotated[
        bool, typer.Option(help="Every page of the mix once (quality runs).")
    ] = False,
    limit: Annotated[int, typer.Option(help="With --each-page-once: at most this many.")] = 0,
    dataset: Path = DATASET,
    seed: int = 0,
) -> None:
    """Generate a workload trace from OmniDocBench."""
    import random

    from schedocr.bench import trace as traces
    from schedocr.bench.dataset import Mix, load_pages, select

    pages = select(load_pages(dataset), Mix(mix))
    meta = {"mix": mix, "dataset": str(dataset)}
    if each_page_once:
        if limit:
            pages = random.Random(seed).sample(pages, min(limit, len(pages)))
        t = traces.each_page_once(pages, pages_per_s, seed, meta)
    else:
        t = traces.poisson(pages, jobs, pages_per_s, seed, meta=meta)
    traces.write_trace(t, out)
    last = t.jobs[-1].at_ns / 1e9
    typer.echo(f"wrote {out}: {len(t.jobs)} jobs, {t.pages} pages, last arrival {last:.1f} s")


@app.command()
def replay(
    trace_file: Annotated[Path, typer.Argument(help="Trace to replay.")],
    out: Annotated[Path, typer.Option(help="Result directory.")],
    budget_gib: Annotated[float, typer.Option(help="VRAM budget per worker.")] = 4.0,
    workers: int = 1,
    baseline: Annotated[str, typer.Option(help="B0, B1, P or P+admission.")] = "B1",
    set_: Annotated[
        list[str] | None,
        typer.Option("--set", help="Override one policy switch of the baseline: switch=value."),
    ] = None,
    pages_root: Path = DATASET / "images",
    catalog: Path = Path("configs/models.yaml"),
    profile: Path = Path("configs/profiles/rtx5060ti_20261216.yaml"),
    assembly_processes: int = 2,
    device: int = 0,
    overwrite: Annotated[bool, typer.Option(help="Replace results already in --out.")] = False,
) -> None:
    """Replay a trace through the planner, GPU workers and assembly."""
    import logging

    from schedocr.bench.replay import replay as run_replay
    from schedocr.bench.trace import read_trace
    from schedocr.core.events import Ev
    from schedocr.eventlog import read_events

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cfg = _run_config(
        out=out,
        pages_root=pages_root,
        catalog=catalog,
        profile=profile,
        budget_gib=budget_gib,
        workers=workers,
        baseline=baseline,
        set_=set_,
        assembly_processes=assembly_processes,
        device=device,
        overwrite=overwrite,
    )
    run_replay(read_trace(trace_file), cfg)
    events = out / "events.jsonl"
    done = list(read_events(events, Ev.JOB_DONE))
    failed = list(read_events(events, Ev.JOB_FAILED))
    [end] = read_events(events, Ev.RUN_END)
    on_time = sum(e["on_time"] for e in done)
    typer.echo(
        f"{len(done)} jobs done ({on_time} on time), {len(failed)} failed, "
        f"{end['ts_ns'] / 1e9:.1f} s; results in {out}"
    )


def _run_config(
    *,
    out: Path,
    pages_root: Path,
    catalog: Path,
    profile: Path,
    budget_gib: float,
    workers: int,
    baseline: str,
    set_: list[str] | None,
    assembly_processes: int,
    device: int,
    overwrite: bool,
) -> RunConfig:
    """A node's run configuration: a baseline's policy switches, with ``--set`` overrides."""
    from schedocr.bench.replay import RunConfig
    from schedocr.planner.policies import BASELINES, SWITCHES

    if baseline not in BASELINES:
        raise typer.BadParameter(f"unknown baseline {baseline} (known: {', '.join(BASELINES)})")
    switches = dict(BASELINES[baseline])
    for item in set_ or []:
        switch, _, value = item.partition("=")
        if switch not in SWITCHES or not value:
            raise typer.BadParameter(f"--set {item}: expected one of {', '.join(SWITCHES)}=value")
        switches[switch] = value
    return RunConfig(
        out=out,
        pages_root=pages_root,
        catalog=catalog,
        profile=profile,
        budget_bytes=gib_to_bytes(budget_gib),
        workers=workers,
        switches=switches,
        assembly_processes=assembly_processes,
        device_index=device,
        run_id=out.name,
        extra={"baseline": baseline},
        overwrite=overwrite,
    )


@app.command()
def node(
    name: Annotated[str, typer.Option(help="Node name, as the dispatcher knows it.")],
    dispatcher: Annotated[str, typer.Option(help="Dispatcher address, e.g. tcp://host:5600.")],
    out: Annotated[Path, typer.Option(help="Result directory of this node.")],
    budget_gib: Annotated[float, typer.Option(help="VRAM budget per worker.")] = 4.0,
    workers: int = 1,
    baseline: Annotated[str, typer.Option(help="B0, B1, P, P+admission or P+length.")] = "P",
    set_: Annotated[
        list[str] | None,
        typer.Option("--set", help="Override one policy switch of the baseline: switch=value."),
    ] = None,
    pages_root: Path = DATASET / "images",
    catalog: Path = Path("configs/models.yaml"),
    profile: Path = Path("configs/profiles/rtx5060ti_20261216.yaml"),
    assembly_processes: int = 2,
    device: int = 0,
    overwrite: Annotated[bool, typer.Option(help="Replace results already in --out.")] = False,
) -> None:
    """Serve the jobs a dispatcher routes here (phase 2), until it says stop."""
    import logging

    from schedocr.bench.replay import run_node
    from schedocr.cluster.link import DispatcherLink
    from schedocr.core.ids import PageId
    from schedocr.node.render import PageRef

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cfg = _run_config(
        out=out,
        pages_root=pages_root,
        catalog=catalog,
        profile=profile,
        budget_gib=budget_gib,
        workers=workers,
        baseline=baseline,
        set_=set_,
        assembly_processes=assembly_processes,
        device=device,
        overwrite=overwrite,
    )
    refs: dict[PageId, PageRef] = {}
    link = DispatcherLink(dispatcher, name, refs)
    try:
        run_node(cfg, link, refs, {"node": name, "dispatcher": dispatcher}, name=name)
    finally:
        link.close()
    typer.echo(f"node {name} stopped; results in {out}")


@app.command()
def dispatch(
    trace_file: Annotated[Path, typer.Argument(help="Trace to replay.")],
    out: Annotated[Path, typer.Option(help="Result directory of the dispatcher.")],
    nodes: Annotated[str, typer.Option(help="Node names, comma-separated.")],
    router: Annotated[str, typer.Option(help="rr, ll or state.")] = "state",
    bind: str = "tcp://127.0.0.1:5600",
    pages_root: Path = DATASET / "images",
    overwrite: Annotated[bool, typer.Option(help="Replace results already in --out.")] = False,
    resume: Annotated[
        bool, typer.Option(help="Take over from a dispatcher that died, with the same --out.")
    ] = False,
) -> None:
    """Replay a trace through a dispatcher routing whole jobs to nodes (phase 2)."""
    import logging

    from schedocr.bench.dispatch import dispatch_trace
    from schedocr.bench.trace import read_trace
    from schedocr.dispatch.routing import ROUTERS

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    if router not in ROUTERS:
        raise typer.BadParameter(f"unknown router {router} (known: {', '.join(ROUTERS)})")
    names = [n for n in nodes.split(",") if n]
    dispatch_trace(
        read_trace(trace_file), pages_root, names, router, bind, out, overwrite, resume=resume
    )
    typer.echo(f"dispatcher done; results in {out}")


@app.command()
def reference(
    trace_file: Annotated[Path, typer.Argument(help="Trace whose pages to run.")],
    out: Annotated[Path, typer.Option(help="Result directory.")],
    pages_root: Path = DATASET / "images",
    catalog: Path = Path("configs/models.yaml"),
    device: int = 0,
) -> None:
    """Run PaddleOCR's own PP-StructureV3 on a trace's pages (the quality reference)."""
    from schedocr.bench.reference import run_reference
    from schedocr.bench.trace import read_trace
    from schedocr.config.loader import load_catalog

    run_reference(
        read_trace(trace_file), pages_root, load_catalog(catalog), out, device_index=device
    )
    typer.echo(f"reference pages in {out / 'pages'}")


@app.command("paddlex-serving")
def paddlex_serving(
    trace_file: Annotated[Path, typer.Argument(help="Trace to replay.")],
    out: Annotated[Path, typer.Option(help="Result directory.")],
    budget_gib: Annotated[float, typer.Option(help="VRAM budget of the pipeline.")] = 8.0,
    pages_root: Path = DATASET / "images",
    catalog: Path = Path("configs/models.yaml"),
    profile: Path = Path("configs/profiles/rtx5060ti_20261216.yaml"),
    device: int = 0,
    overwrite: Annotated[bool, typer.Option(help="Replace results already in --out.")] = False,
) -> None:
    """Replay a trace through PaddleX-style serving: one pipeline, one job at a time (D-12)."""
    from schedocr.bench.paddlex_serving import serve_trace
    from schedocr.bench.trace import read_trace
    from schedocr.config.loader import load_catalog, load_profiles
    from schedocr.runtime.budget import BudgetSplit, outside_allocator

    context = load_profiles(profile).context_bytes
    budget = BudgetSplit(gib_to_bytes(budget_gib), outside_allocator(context))
    serve_trace(
        read_trace(trace_file),
        pages_root,
        load_catalog(catalog),
        budget,
        out,
        device_index=device,
        overwrite=overwrite,
    )
    typer.echo(f"run in {out}")


@app.command()
def score(
    runs: Annotated[list[Path], typer.Argument(help="Result directories (with pages/*.md).")],
    cdm: Annotated[bool, typer.Option(help="Score formulas with CDM (Docker image).")] = False,
    annotations: Path = DATASET / "OmniDocBench.json",
    workers: int = 4,
) -> None:
    """Score runs with OmniDocBench's official evaluation (``make setup-eval`` first)."""
    from schedocr.bench.quality import score_run

    header = f"{'run':40} {'pages':>5} {'text ED':>8} {'form ED':>8} {'TEDS':>6} {'RO ED':>7}"
    rows = []
    for run in runs:
        s = score_run(run, annotations, cdm=cdm, workers=workers)
        cdm_cols = "" if s.formula_cdm is None else f" {s.formula_cdm:6.2f} {s.overall:7.2f}"
        rows.append(
            f"{run.name:40} {s.pages:5d} {s.text_edit:8.4f} {s.formula_edit:8.4f} "
            f"{s.table_teds:6.2f} {s.reading_order_edit:7.4f}{cdm_cols}"
        )
    typer.echo(header + (f" {'CDM':>6} {'Overall':>7}" if cdm else ""))
    typer.echo("\n".join(rows))


@app.command()
def report(
    runs: Annotated[list[Path], typer.Argument(help="Result directories.")],
) -> None:
    """Metrics of runs (on-time rate, goodput, latency, memory); writes metrics.json."""
    from schedocr.bench.memory_check import memory_ok
    from schedocr.bench.metrics import run_metrics
    from schedocr.core.units import MIB

    typer.echo(
        f"{'run':32} {'jobs':>4} {'fail':>4} {'rej':>4} {'on time':>7} {'short':>5} {'long':>5} "
        f"{'good/s':>6} "
        f"{'pages/s':>7} {'p50 s':>6} {'p95 s':>6} {'short95':>7} {'OOM':>4} {'loads':>5} "
        f"{'held MiB':>8}"
    )
    discarded = []
    for run in runs:
        if memory_ok(run) is False:  # 04-experiments §4.1: discarded, not reported
            discarded.append(run.name)
            continue
        m = run_metrics(run)
        peak = max(m.reserved_peak_bytes.values(), default=0) // MIB
        typer.echo(
            f"{run.name:32} {m.jobs:4d} {m.jobs_failed:4d} {m.jobs_rejected:4d} "
            f"{m.on_time_rate:7.2f} {m.short_on_time_rate:5.2f} {m.long_on_time_rate:5.2f} "
            f"{m.goodput_pages_s:6.3f} {m.throughput_pages_s:7.3f} {m.page_p50_s:6.1f} "
            f"{m.page_p95_s:6.1f} {m.short_job_p95_s:7.1f} {m.ooms:4d} {m.loads:5d} {peak:8d}"
        )
    if discarded:
        typer.echo(f"discarded (failed the memory check, see memory.json): {', '.join(discarded)}")


@app.command("fit-length")
def fit_length_cmd(
    runs: Annotated[list[Path], typer.Argument(help="Result directories with logged inputs.")],
    model: Annotated[str, typer.Option(help="Model key, e.g. formula/pp-formulanet-plus-l.")],
    profile: Path = Path("configs/profiles/rtx5060ti_20261216.yaml"),
    write: Annotated[bool, typer.Option(help="Store the fitted model in the profile.")] = False,
) -> None:
    """Fit an output-length model from the inputs runs logged (03-design §3.8)."""
    from dataclasses import replace

    from schedocr.config.loader import load_profiles, save_profiles
    from schedocr.core.kinds import ModelKey
    from schedocr.core.profile import ProfileSet
    from schedocr.profiling.length import fit_length, logged_items

    fit = fit_length(logged_items(runs, model))
    typer.echo(
        f"{model}: {fit.items} inputs, held-out rank correlation {fit.spearman:.3f}, "
        f"median relative error {fit.median_rel_err:.3f}"
    )
    typer.echo(f"  log(tokens) = {fit.model.intercept:.3f} + " + " + ".join(
        f"{c:.3f} {n}" for n, c in fit.model.coef.items()))  # fmt: skip
    if write:
        profiles = load_profiles(profile)
        key = ModelKey.parse(model)
        updated = [replace(p, output=fit.model) if p.model == key else p for p in profiles]
        source = yaml_source(profile) + f"; output length fitted on {len(runs)} runs"
        save_profiles(ProfileSet(profiles.gpu, profiles.context_bytes, updated), profile, source)
        typer.echo(f"  written to {profile}")


def yaml_source(profile: Path) -> str:
    import yaml

    return str(yaml.safe_load(profile.read_text()).get("source", ""))


if __name__ == "__main__":
    app()

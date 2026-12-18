"""The research command line: traces, runs against a node, reports (``schedocr-bench``)."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import typer

from schedocr.core.units import gib_to_bytes

if TYPE_CHECKING:
    from schedocr_bench.replay import RunConfig

app = typer.Typer(no_args_is_help=True, add_completion=False)


@app.callback()
def main() -> None:
    """SchedOCR experiments."""


DATASET = Path("data/omnidocbench")


@app.command()
def trace(
    out: Annotated[Path, typer.Argument(help="Trace file to write (JSONL).")],
    jobs: Annotated[int, typer.Option(help="Jobs (Poisson traces).")] = 30,
    pages_per_s: Annotated[float, typer.Option(help="Offered load, pages per second.")] = 0.25,
    mix: Annotated[str, typer.Option(help="mixed or formula.")] = "mixed",
    each_page_once: Annotated[
        bool, typer.Option(help="Every page of the mix once, as one-page jobs (smoke runs).")
    ] = False,
    limit: Annotated[int, typer.Option(help="With --each-page-once: at most this many.")] = 0,
    dataset: Path = DATASET,
    seed: int = 0,
) -> None:
    """Generate a workload trace from OmniDocBench."""
    import random

    from schedocr_bench import trace as traces
    from schedocr_bench.dataset import Mix, load_pages, select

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
    baseline: Annotated[str, typer.Option(help="B0, B1 or P.")] = "B1",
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
    in_process: Annotated[
        bool, typer.Option(help="Feed the node loop directly instead of a server over HTTP.")
    ] = False,
) -> None:
    """Replay a trace against a fresh server (planner, GPU workers, assembly)."""
    import logging

    from schedocr.core.events import Ev
    from schedocr.eventlog import read_events
    from schedocr_bench.replay import replay as over_http
    from schedocr_bench.replay import replay_in_process
    from schedocr_bench.trace import read_trace

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)  # a line per request otherwise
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
    problems = (replay_in_process if in_process else over_http)(read_trace(trace_file), cfg)
    events = out / "events.jsonl"
    done = list(read_events(events, Ev.JOB_DONE))
    failed = list(read_events(events, Ev.JOB_FAILED))
    [end] = read_events(events, Ev.RUN_END)
    on_time = sum(e["on_time"] for e in done)
    typer.echo(
        f"{len(done)} jobs done ({on_time} on time), {len(failed)} failed, "
        f"{end['ts_ns'] / 1e9:.1f} s; results in {out}"
    )
    if problems:
        typer.echo(f"not reported: {'; '.join(problems)}")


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
    """A run's configuration: a baseline's policy switches, with ``--set`` overrides."""
    from schedocr.node.build import NodeConfig
    from schedocr.planner.policies import BASELINES, SWITCHES
    from schedocr_bench.replay import RunConfig

    if baseline not in BASELINES:
        raise typer.BadParameter(f"unknown baseline {baseline} (known: {', '.join(BASELINES)})")
    switches = dict(BASELINES[baseline])
    for item in set_ or []:
        switch, _, value = item.partition("=")
        if switch not in SWITCHES or not value:
            raise typer.BadParameter(f"--set {item}: expected one of {', '.join(SWITCHES)}=value")
        switches[switch] = value
    node = NodeConfig(
        catalog=catalog,
        profile=profile,
        budget_bytes=gib_to_bytes(budget_gib),
        workers=workers,
        switches=switches,
        assembly_processes=assembly_processes,
        device_index=device,
    )
    return RunConfig(
        node=node,
        out=out,
        pages_root=pages_root,
        run_id=out.name,
        extra={"baseline": baseline},
        overwrite=overwrite,
    )


@app.command()
def report(
    runs: Annotated[list[Path], typer.Argument(help="Result directories.")],
) -> None:
    """Metrics of runs (on-time rate, goodput, latency, memory); writes metrics.json."""
    from schedocr.core.units import MIB
    from schedocr_bench.metrics import run_metrics
    from schedocr_bench.verdict import problems

    typer.echo(
        f"{'run':32} {'jobs':>4} {'fail':>4} {'on time':>7} {'short':>5} {'long':>5} "
        f"{'good/s':>6} "
        f"{'pages/s':>7} {'p50 s':>6} {'p95 s':>6} {'short95':>7} {'OOM':>4} {'loads':>5} "
        f"{'held MiB':>8}"
    )
    discarded = []
    for run in runs:
        found = problems(run)
        if found:  # 04-experiments §4.1: discarded, not reported
            discarded.append(f"{run.name} ({'; '.join(found)})")
            continue
        m = run_metrics(run)
        peak = max(m.reserved_peak_bytes.values(), default=0) // MIB
        typer.echo(
            f"{run.name:32} {m.jobs:4d} {m.jobs_failed:4d} "
            f"{m.on_time_rate:7.2f} {m.short_on_time_rate:5.2f} {m.long_on_time_rate:5.2f} "
            f"{m.goodput_pages_s:6.3f} {m.throughput_pages_s:7.3f} {m.page_p50_s:6.1f} "
            f"{m.page_p95_s:6.1f} {m.short_job_p95_s:7.1f} {m.ooms:4d} {m.loads:5d} {peak:8d}"
        )
    for line in discarded:
        typer.echo(f"discarded: {line}")


@app.command("log-mlflow")
def log_mlflow(
    runs: Annotated[list[Path], typer.Argument(help="Result directories.")],
    tracking_uri: str = "sqlite:///results/mlflow.db",
    artifacts: Path = Path("results/mlartifacts"),
) -> None:
    """Log finished runs to MLflow (run it where MLflow is installed: make mlflow-log)."""
    from schedocr_bench.tracking import log_runs

    logged = log_runs(runs, tracking_uri, artifacts)
    typer.echo(f"logged {len(logged)} new runs to {tracking_uri}")


if __name__ == "__main__":
    app()

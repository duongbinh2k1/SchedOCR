"""The research command line: traces, runs against a node, reports (``schedocr-bench``)."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import typer

from schedocr.config import defaults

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
    policy: Annotated[str, typer.Option(help="Policy preset: B0, B1 or P.")] = "P",
    set_: Annotated[
        list[str] | None,
        typer.Option("--set", help="Override one switch of the preset: switch=value."),
    ] = None,
    pages_root: Path = DATASET / "images",
    catalog: Path = defaults.CATALOG,
    profile: Path = defaults.PROFILE,
    assembly_processes: int = 2,
    device: int = 0,
    overwrite: Annotated[bool, typer.Option(help="Replace results already in --out.")] = False,
    port: Annotated[
        int, typer.Option(help="The server's port (0: any free one; 8000 for `make monitoring`).")
    ] = 0,
) -> None:
    """Replay a trace against a fresh server (planner, GPU workers, assembly)."""
    import logging

    from schedocr.core.events import Ev
    from schedocr.eventlog import read_events
    from schedocr.logs import log_to
    from schedocr_bench.metrics import compute
    from schedocr_bench.replay import replay
    from schedocr_bench.trace import read_trace

    log_to()  # the product's one format
    logging.getLogger("httpx").setLevel(logging.WARNING)  # a line per request otherwise
    cfg = _run_config(
        out=out,
        pages_root=pages_root,
        catalog=catalog,
        profile=profile,
        budget_gib=budget_gib,
        workers=workers,
        policy=policy,
        set_=set_,
        assembly_processes=assembly_processes,
        device=device,
        overwrite=overwrite,
        port=port,
    )
    problems = replay(read_trace(trace_file), cfg)
    events = out / "events.jsonl"
    if not events.exists():
        typer.echo(f"no event log: {'; '.join(problems)}", err=True)
        raise typer.Exit(1)
    m = compute(read_events(events))
    ended = any(True for _ in read_events(events, Ev.RUN_END))
    span = f"{m.span_s:.1f} s from the first arrival" if ended else "did not end"
    on_time = round(m.on_time_rate * m.jobs) if m.jobs else 0
    typer.echo(
        f"{m.jobs_done} jobs done ({on_time} on time), {m.jobs_failed} failed, {span}; "
        f"results in {out}"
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
    policy: str,
    set_: list[str] | None,
    assembly_processes: int,
    device: int,
    overwrite: bool,
    port: int = 0,
) -> RunConfig:
    """A run's configuration: a preset's policy switches, with ``--set`` overrides."""
    from schedocr.node.build import NodeConfig
    from schedocr_bench.replay import RunConfig

    try:
        node = NodeConfig.from_policy(
            policy,
            set_ or (),
            catalog=catalog,
            profile=profile,
            budget_gib=budget_gib,
            workers=workers,
            assembly_processes=assembly_processes,
            device_index=device,
        )
    except ValueError as e:
        raise typer.BadParameter(str(e)) from None
    return RunConfig(
        node=node,
        out=out,
        pages_root=pages_root,
        run_id=out.name,
        extra={"policy": policy},
        overwrite=overwrite,
        port=port,
    )


@app.command()
def report(
    runs: Annotated[list[Path], typer.Argument(help="Result directories.")],
) -> None:
    """Metrics of runs (on-time rate, goodput, latency, memory); writes metrics.json."""
    from schedocr.core.units import MIB
    from schedocr_bench.metrics import RunMetrics, run_metrics, summarize
    from schedocr_bench.verdict import problems

    runs = list({run.resolve(): run for run in runs}.values())  # one directory, however named
    names = [run.name for run in runs]
    if twice := sorted({name for name in names if names.count(name) > 1}):
        # repeats are grouped by name: two runs of one name would be one in the summary
        raise typer.BadParameter(f"runs named alike: {', '.join(twice)}", param_hint="RUNS")
    typer.echo(
        f"{'run':32} {'jobs':>4} {'fail':>4} {'on time':>7} {'short':>5} {'long':>5} "
        f"{'good/s':>6} "
        f"{'pages/s':>7} {'p50 s':>6} {'p95 s':>6} {'short95':>7} {'OOM':>4} {'ld OOM':>6} "
        f"{'loads':>5} {'held MiB':>8}"
    )
    discarded = []
    reported: dict[str, RunMetrics] = {}
    for run in runs:
        found = problems(run)
        if found:  # 04-experiments §4.1: discarded, not reported
            discarded.append(f"{run.name} ({'; '.join(found)})")
            continue
        m = reported[run.name] = run_metrics(run)
        peak = max(m.reserved_peak_bytes.values(), default=0) // MIB
        typer.echo(
            f"{run.name:32} {m.jobs:4d} {m.jobs_failed:4d} "
            f"{m.on_time_rate:7.2f} {m.short_on_time_rate:5.2f} {m.long_on_time_rate:5.2f} "
            f"{m.goodput_pages_s:6.3f} {m.throughput_pages_s:7.3f} {m.page_p50_s:6.1f} "
            f"{m.page_p95_s:6.1f} {m.short_job_p95_s:7.1f} {m.ooms:4d} {m.load_ooms:6d} "
            f"{m.loads:5d} {peak:8d}"
        )
    for line in discarded:
        typer.echo(f"discarded: {line}")
    summary = summarize(reported)
    if any(n > 1 for n, _ in summary.values()):
        typer.echo("\nmean (min-max) over repeats")
        for config, (n, fields) in summary.items():
            cells = ", ".join(
                f"{name} {mean:.3g} ({low:.3g}-{high:.3g}{'' if k == n else f', of {k}'})"
                for name, (mean, low, high, k) in fields.items()
            )
            typer.echo(f"{config} x{n}: {cells}")


@app.command()
def compare(
    runs: Annotated[list[Path], typer.Argument(help="Pairs of runs: A B [A B ...].")],
) -> None:
    """Jobs on time in B and not in A, and the reverse, per pair on one trace and pooled over
    traces. Every A is one system and every B another, all with one budget."""
    import json

    from schedocr.eventlog import read_events
    from schedocr_bench.metrics import on_time_jobs, sign_test
    from schedocr_bench.verdict import problems

    if len(runs) % 2:
        raise typer.BadParameter("give runs in pairs", param_hint="RUNS")
    for run in runs:
        if found := problems(run):
            raise typer.BadParameter(f"{run} is not reported: {found[0]}", param_hint="RUNS")
    configs = [json.loads((run / "config.json").read_text(encoding="utf-8")) for run in runs]
    for side in (configs[::2], configs[1::2]):
        if any(c["switches"] != side[0]["switches"] for c in side):
            raise typer.BadParameter("each side of the pairs must be one system", param_hint="RUNS")
    if configs[0]["switches"] == configs[1]["switches"]:
        raise typer.BadParameter("both sides are the same system", param_hint="RUNS")
    if any(
        (c["budget_bytes"], c["workers"]) != (configs[0]["budget_bytes"], configs[0]["workers"])
        for c in configs
    ):
        raise typer.BadParameter("runs of different budgets or workers", param_hint="RUNS")
    traces = [c["trace"] for c in configs]
    if traces[::2] != traces[1::2]:
        raise typer.BadParameter("the runs of a pair must replay one trace", param_hint="RUNS")
    if any(t in traces[: 2 * i] for i, t in enumerate(traces[::2])):
        raise typer.BadParameter("a trace given twice counts its jobs twice", param_hint="RUNS")
    total_a = total_b = 0
    for run_a, run_b in zip(runs[::2], runs[1::2], strict=True):
        a, b = (on_time_jobs(read_events(r / "events.jsonl")) for r in (run_a, run_b))
        only_a = sum(a[j] and not b[j] for j in a)
        only_b = sum(b[j] and not a[j] for j in a)
        total_a, total_b = total_a + only_a, total_b + only_b
        typer.echo(
            f"{run_a.name} {sum(a.values())}, {run_b.name} {sum(b.values())} of {len(a)} on time; "
            f"only one of them: {only_a} against {only_b} (p = {sign_test(only_a, only_b):.3f})"
        )
    if len(runs) > 2:
        p = sign_test(total_a, total_b)
        typer.echo(f"all pairs: {total_a} against {total_b} (p = {p:.3f}, two-sided sign test)")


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

"""The measurement command line: traces, runs against a node, reports (``schedocr-bench``)."""

from __future__ import annotations

from contextlib import nullcontext
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import typer

from schedocr.config import defaults
from schedocr_bench.attempt import Rerun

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
    try:
        traces.write_trace(t, out)
    except FileExistsError as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(1) from None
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
    from schedocr_bench import rundir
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
    events = out / rundir.EVENTS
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
    from schedocr.core.units import gib_to_bytes
    from schedocr.node.build import NodeConfig
    from schedocr.planner.policies import resolve_switches
    from schedocr_bench.replay import RunConfig

    try:
        switches = resolve_switches(policy, set_ or ())
    except ValueError as e:
        raise typer.BadParameter(str(e)) from None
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
        extra={"policy": policy},
        overwrite=overwrite,
        port=port,
    )


@app.command()
def attempt(
    out: Annotated[Path, typer.Argument(help="Result directory of the run.")],
    replay: Annotated[
        list[str], typer.Argument(help="After --: a trace, and options of `replay`.")
    ],
    port: Annotated[int, typer.Option(envvar="PORT", help="As for `replay`.")] = 0,
    rerun: Annotated[
        list[Rerun] | None,
        typer.Option(envvar="RERUN", help="Make a finished run again if it is ..."),
    ] = None,
    dry: Annotated[bool, typer.Option(envvar="DRY", help="Only say what would be done.")] = False,
    must_pass: Annotated[
        bool, typer.Option(envvar="MUST_PASS", help="Fail unless reported, with no failed job.")
    ] = False,
) -> None:
    """One run of an experiment, unless it is there already: waits until other programs leave
    the machine to it, and tries again if it breaks off or is disturbed."""
    from schedocr.runtime.checks import BUSY_BYTES, gpu_state
    from schedocr_bench import attempt as attempts
    from schedocr_bench.cpu_check import wait_until_quiet

    def say(text: str) -> None:
        typer.echo(f"[{datetime.now():%H:%M:%S}] {text}")

    device = int(replay[replay.index("--device") + 1]) if "--device" in replay else 0
    try:
        with nullcontext() if dry else attempts.one_at_a_time(say):
            attempts.attempt(
                out,
                replay,
                wait_until_quiet=lambda: wait_until_quiet(
                    lambda: gpu_state(device).used_bytes, BUSY_BYTES, say
                ),
                say=say,
                port=port,
                rerun=rerun or (),
                dry=dry,
                must_pass=must_pass,
            )
    except attempts.StopError as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(1) from None


@app.command()
def report(
    runs: Annotated[list[Path], typer.Argument(help="Result directories.")],
) -> None:
    """Metrics of runs (on-time rate, goodput, latency, memory); writes metrics.json."""
    from schedocr_bench import report as reports

    runs = list({run.resolve(): run for run in runs}.values())  # one directory, however named
    names = [run.name for run in runs]
    if twice := sorted({name for name in names if names.count(name) > 1}):
        # repeats are grouped by name: two runs of one name would be one in the summary
        raise typer.BadParameter(f"runs named alike: {', '.join(twice)}", param_hint="RUNS")
    for line in reports.report(runs):
        typer.echo(line)


@app.command()
def compare(
    runs: Annotated[list[Path], typer.Argument(help="Pairs of runs: A B [A B ...].")],
) -> None:
    """Jobs on time in B and not in A, and the reverse, per pair on one trace and pooled over
    traces. Every A is one system and every B another, all with one budget."""
    from schedocr_bench import compare as comparison

    try:
        pairs = comparison.compare(runs)
    except ValueError as e:
        raise typer.BadParameter(str(e), param_hint="RUNS") from None
    for run_a, run_b, pair in zip(runs[::2], runs[1::2], pairs, strict=True):
        typer.echo(
            f"{run_a.name} {pair.on_time_a}, {run_b.name} {pair.on_time_b} of {pair.jobs} on time; "
            f"only one of them: {pair.only_a} against {pair.only_b} (p = {pair.p:.3f})"
        )
    if len(pairs) > 1:
        a, b = sum(p.only_a for p in pairs), sum(p.only_b for p in pairs)
        p = comparison.sign_test(a, b)
        typer.echo(f"all pairs: {a} against {b} (p = {p:.3f}, two-sided sign test)")


@app.command("log-mlflow")
def log_mlflow(
    runs: Annotated[list[Path], typer.Argument(help="Result directories.")],
    tracking_uri: str = "sqlite:///results/mlflow.db",
    artifacts: Path = Path("results/mlartifacts"),
    again: Annotated[
        bool, typer.Option(help="Also those logged already (the metrics have changed).")
    ] = False,
) -> None:
    """Log finished runs to MLflow (run it where MLflow is installed: make mlflow-log)."""
    from schedocr_bench.tracking import log_runs

    logged = log_runs(runs, tracking_uri, artifacts, again)
    typer.echo(f"logged {len(logged)} runs to {tracking_uri}")


if __name__ == "__main__":
    app()

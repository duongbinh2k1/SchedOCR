"""Command-line entry points."""

from __future__ import annotations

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
        f"GPU {device}: {state.used_bytes // MIB} MiB used of {state.total_bytes // MIB} MiB "
        f"(busy above {BUSY_BYTES // MIB} MiB)"
    )
    if not state.free_for_experiments:
        typer.echo("FAIL: another process is using the GPU", err=True)
        raise typer.Exit(1)
    typer.echo("PASS")


@app.command("check-budget")
def check_budget(
    budget_gib: float = typer.Option(4.0, help="Worker budget to verify."),
    context_mib: int = typer.Option(230, help="Device memory outside the allocator."),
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


if __name__ == "__main__":
    app()

"""Command-line entry points."""

from __future__ import annotations

import typer

from schedocr import __version__

app = typer.Typer(no_args_is_help=True, add_completion=False)


@app.command()
def version() -> None:
    """Print the package version."""
    typer.echo(__version__)


@app.callback()
def main() -> None:
    """SchedOCR command line."""

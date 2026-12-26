"""Finished runs into MLflow, one MLflow run per result directory.

MLflow has an environment of its own, apart from Paddle's (``make mlflow-log``,
docs/07-environment.md), so it is imported only when called.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from schedocr.eventlog import read_events
from schedocr_bench import rundir
from schedocr_bench.metrics import compute
from schedocr_bench.verdict import problems

ARTIFACTS = (
    rundir.CONFIG, rundir.METRICS, rundir.MEMORY, rundir.CPU, rundir.CLIENT, rundir.VERDICT,
)  # fmt: skip
PATH_TAG = "schedocr.path"
FINISHED_TAG = "schedocr.finished"  # the verdict's mtime: a rerun into the same path differs


def params_of(config: Mapping[str, Any]) -> dict[str, str]:
    """The run's configuration, flattened: ``switches.order``, ``trace.seed``, ..."""
    flat: dict[str, str] = {}

    def walk(prefix: str, value: Any) -> None:
        if isinstance(value, Mapping):
            for k, v in value.items():
                walk(f"{prefix}.{k}" if prefix else str(k), v)
        elif not isinstance(value, list):  # argv and such stay in config.json
            flat[prefix] = str(value)[:500]

    walk("", config)
    flat.pop("server.clock_origin_ns", None)  # a clock reading, not a setting
    if trace := rundir.trace_of(config):
        flat["trace.file"] = trace
    return flat


def metrics_of(run: Path, workers: int = 1) -> dict[str, float]:
    m = compute(read_events(run / rundir.EVENTS)).as_dict()
    out = {k: float(v) for k, v in m.items() if isinstance(v, int | float) and math.isfinite(v)}
    # peak_bytes is device-wide on WSL2: a worker's own only when it is alone
    alone = workers == 1
    for kind in ("peak_bytes", "reserved_peak_bytes") if alone else ("reserved_peak_bytes",):
        for worker, value in m[kind].items():
            out[f"{kind}.{worker}"] = float(value)
    return out


def log_runs(
    runs: Iterable[Path], tracking_uri: str, artifacts: Path, again: bool = False
) -> list[str]:
    """Log the runs not logged yet, or all with ``again``; returns those logged. The experiment is
    named after the parent directory (``results/runs/e1/P_4g_r1`` -> ``e1``). An earlier run
    logged from the same directory is deleted."""
    import mlflow

    mlflow.set_tracking_uri(tracking_uri)
    client = mlflow.MlflowClient()
    logged = []
    for run in runs:
        run = run.resolve()
        if not (run / rundir.VERDICT).exists():
            continue  # not finished
        name = run.parent.name
        experiment = client.get_experiment_by_name(name)
        experiment_id = (
            experiment.experiment_id
            if experiment is not None
            else client.create_experiment(name, (artifacts / name).resolve().as_uri())
        )
        finished = str((run / rundir.VERDICT).stat().st_mtime_ns)
        same_path = client.search_runs(
            [experiment_id], f"tags.`{PATH_TAG}` = '{_quoted(str(run))}'"
        )
        if not again and any(r.data.tags.get(FINISHED_TAG) == finished for r in same_path):
            continue
        for old in same_path:
            client.delete_run(old.info.run_id)
        config = rundir.read(run, rundir.CONFIG)
        found = problems(run)
        with mlflow.start_run(experiment_id=experiment_id, run_name=run.name):
            mlflow.log_params(params_of(config))
            if (run / rundir.EVENTS).exists():
                mlflow.log_metrics(metrics_of(run, int(config.get("workers", 1))))
            mlflow.set_tags(
                {
                    PATH_TAG: str(run),
                    FINISHED_TAG: finished,
                    "reported": str(not found).lower(),
                    "problems": "; ".join(found),
                    "commit": str(config.get("commit")),
                }
            )
            for name_ in ARTIFACTS:
                if (run / name_).exists():
                    mlflow.log_artifact(str(run / name_))
        logged.append(str(run))
    return logged


def _quoted(value: str) -> str:
    """Escaped for single quotes in an MLflow search filter."""
    return value.replace("\\", "\\\\").replace("'", "\\'")

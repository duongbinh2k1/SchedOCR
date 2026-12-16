"""Quality scoring with OmniDocBench's official end-to-end evaluation.

The scorer pins old libraries, so it runs out of process: in ``.venv-eval`` (``make
setup-eval``; formulas by edit distance only) or in the official Docker image, which has the
TeX tools CDM needs. Only the image's runtime is used; the pinned source tree is mounted
over it, so both runtimes run the same code. This module prepares the scorer's inputs and
reads its results; it imports nothing of the scorer.
"""

from __future__ import annotations

import json
import os
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

import yaml

SCORER_DIR = Path("external/OmniDocBench")
SCORER_PYTHON = Path(".venv-eval/bin/python")
SCORER_IMAGE = "ghcr.io/zeng-weijun/omnidocbench-eval:repro-ubuntu2204"
SCORE_DIR = "score"


class ScorerRuntime(StrEnum):
    VENV = "venv"
    DOCKER = "docker"


@dataclass(frozen=True, slots=True)
class Scores:
    """Headline end-to-end numbers: edit distances on 0-1 (lower is better, averaged over
    pages as the leaderboard does), TEDS and CDM on 0-100."""

    pages: int
    text_edit: float
    formula_edit: float
    table_teds: float
    reading_order_edit: float
    formula_cdm: float | None = None

    @property
    def overall(self) -> float | None:
        """OmniDocBench's Overall: ((1 - text edit) x 100 + TEDS + CDM) / 3; needs CDM."""
        if self.formula_cdm is None:
            return None
        return ((1 - self.text_edit) * 100 + self.table_teds + self.formula_cdm) / 3

    def as_dict(self) -> dict[str, Any]:
        return {**asdict(self), "overall": self.overall}


def ground_truth(records: Sequence[Mapping[str, Any]], markdown: Sequence[str]) -> list[Any]:
    """The annotations of the pages that have a Markdown prediction (matched on the image
    stem), so a run over part of the dataset is scored on that part only."""
    stems = {Path(name).stem for name in markdown}
    picked = [r for r in records if Path(r["page_info"]["image_path"]).stem in stems]
    missing = stems - {Path(r["page_info"]["image_path"]).stem for r in picked}
    if missing:
        raise ValueError(f"{len(missing)} predictions have no annotation, e.g. {min(missing)}")
    return picked


def scorer_config(gt: str, pred: str, cdm: bool, workers: int) -> dict[str, Any]:
    formula = ["Edit_dist", "CDM"] if cdm else ["Edit_dist"]
    return {
        "end2end_eval": {
            "metrics": {
                "text_block": {"metric": ["Edit_dist"]},
                "display_formula": {"metric": formula, "cdm_workers": workers},
                "table": {"metric": ["TEDS", "Edit_dist"], "teds_workers": workers},
                "reading_order": {"metric": ["Edit_dist"]},
            },
            "dataset": {
                "dataset_name": "end2end_dataset",
                "ground_truth": {"data_path": gt},
                "prediction": {"data_path": pred},
                "match_method": "quick_match",
                "match_workers": workers,
            },
        }
    }


def read_scores(metrics: Mapping[str, Any], pages: int) -> Scores:
    """The headline numbers of a scorer's ``*_metric_result.json``."""
    formula = metrics["display_formula"]["all"]
    cdm = formula.get("CDM", {}).get("all")
    return Scores(
        pages=pages,
        text_edit=float(metrics["text_block"]["all"]["Edit_dist"]["ALL_page_avg"]),
        formula_edit=float(formula["Edit_dist"]["ALL_page_avg"]),
        table_teds=float(metrics["table"]["all"]["TEDS"]["all"]) * 100,
        reading_order_edit=float(metrics["reading_order"]["all"]["Edit_dist"]["ALL_page_avg"]),
        formula_cdm=None if cdm is None else float(cdm) * 100,
    )


def score_run(
    run: Path,
    annotations: Path,
    *,
    cdm: bool = False,
    workers: int = 4,
    scorer_dir: Path = SCORER_DIR,
    python: Path = SCORER_PYTHON,
    image: str = SCORER_IMAGE,
) -> Scores:
    """Score ``run/pages/*.md`` against ``annotations``; everything goes to ``run/score/``
    (``scores.json`` holds the headline numbers). CDM needs the Docker runtime."""
    pred = (run / "pages").resolve()
    names = sorted(p.name for p in pred.glob("*.md"))
    if not names:
        raise FileNotFoundError(f"no Markdown pages in {pred}")
    out = (run / SCORE_DIR).resolve()
    out.mkdir(parents=True, exist_ok=True)
    records = json.loads(annotations.read_text(encoding="utf-8"))
    gt = out / "ground_truth.json"
    gt.write_text(json.dumps(ground_truth(records, names), ensure_ascii=False), encoding="utf-8")
    for old in (out / "result").glob("*_metric_result.json"):
        old.unlink()

    runtime = ScorerRuntime.DOCKER if cdm else ScorerRuntime.VENV
    if runtime is ScorerRuntime.VENV:
        config = scorer_config(str(gt), str(pred), cdm, workers)
        cmd = [str(python.absolute()), "-c", _entry(out / "end2end.yaml")]
        env = {**os.environ, "PYTHONPATH": str(scorer_dir.resolve())}
    else:
        config = scorer_config("/in/gt.json", "/in/pred", cdm, workers)
        script = f"cd /out && PYTHONPATH=/odb python -c {_entry(Path('/out/end2end.yaml'))!r}"
        cmd = [
            "docker", "run", "--rm", "--user", f"{os.getuid()}:{os.getgid()}",
            "-e", "HOME=/tmp",
            "-v", f"{scorer_dir.resolve()}:/odb:ro",
            "-v", f"{gt}:/in/gt.json:ro",
            "-v", f"{pred}:/in/pred:ro",
            "-v", f"{out}:/out",
            "--entrypoint", "bash", image, "-lc", script,
        ]  # fmt: skip
        env = dict(os.environ)
    (out / "end2end.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    with (out / "scorer.log").open("w", encoding="utf-8") as log:
        subprocess.run(cmd, cwd=out, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)

    [result] = (out / "result").glob("*_metric_result.json")
    scores = read_scores(json.loads(result.read_text(encoding="utf-8")), len(names))
    (out / "scores.json").write_text(json.dumps(scores.as_dict(), indent=2), encoding="utf-8")
    return scores


def _entry(config: Path) -> str:
    return f"from src.cli import main; main(['-c', {str(config)!r}])"

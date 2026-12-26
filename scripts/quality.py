"""Score the Markdown of finished runs with OmniDocBench's official evaluation (D-28).

    OMNIDOCBENCH=<checkout> OMNIDOCBENCH_PYTHON=<python of its venv> \\
        .venv/bin/python scripts/quality.py results/runs/e1/B0_12g_r1 results/runs/e1/P_12g_r1 ...

The runs must be reported ones that replayed the same pages. A page the trace asks for more
than once is scored once, as the first job that has it got it. No CDM (it needs TeX and
Docker): formulas are scored by edit distance only. The evaluation's own output goes to
results/quality/<run>/, with score.json: the scores, the run, and the command, commit and
OmniDocBench commit that made them. results/quality.txt has one line for every run scored so
far. CPU only, several minutes a run.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from schedocr_bench.provenance import provenance
from schedocr_bench.verdict import problems

OUT = Path("results/quality")
ANNOTATIONS = Path("data/omnidocbench/OmniDocBench.json")
SUMMARY = Path("results/quality.txt")
SCORE = "score.json"
WORKERS = 3


def pages_of(run: Path) -> dict[str, Path]:
    """The Markdown file of each distinct image of the run, by the image's file name."""
    argv = json.loads((run / "config.json").read_text(encoding="utf-8"))["argv"]
    trace = Path(argv[argv.index("replay") + 1])
    pages: dict[str, Path] = {}
    for line in trace.read_text(encoding="utf-8").splitlines():
        job = json.loads(line)
        for page in job.get("pages", []):
            image = Path(page["path"])
            pages.setdefault(image.name, run / "pages" / job["job"] / f"{image.stem}.md")
    return pages


def evaluation() -> tuple[Path, str]:
    """OmniDocBench's checkout and the python of its environment."""
    try:
        checkout = Path(os.environ["OMNIDOCBENCH"]).resolve()
        # not resolved: a venv's python is a link, and is the venv's only by that name
        python = os.path.abspath(os.environ["OMNIDOCBENCH_PYTHON"])
    except KeyError as e:
        sys.exit(f"{e.args[0]} is not set (see the top of this file)")
    if not (checkout / "src" / "cli.py").is_file():
        sys.exit(f"{checkout} is not a checkout of OmniDocBench")
    if not (os.path.isfile(python) and os.access(python, os.X_OK)):
        sys.exit(f"{python} is not a python")
    return checkout, python


def commit_of(checkout: Path) -> str | None:
    """None if it is not a repository of its own (a copy inside another one, say)."""
    git = ["git", "-C", str(checkout), "rev-parse", "--show-toplevel", "HEAD"]
    done = subprocess.run(git, capture_output=True, text=True, check=False)
    top, _, commit = done.stdout.strip().partition("\n")
    return commit if done.returncode == 0 and Path(top) == checkout else None


def score(run: Path, pages: dict[str, Path], checkout: Path, python: str) -> dict[str, Any]:
    out = OUT / f".{run.name}.new"  # takes the place of an earlier score once it is complete
    shutil.rmtree(out, ignore_errors=True)
    (out / "pred").mkdir(parents=True)
    for markdown in pages.values():
        shutil.copy(markdown, out / "pred")
    truth = [
        page
        for page in json.loads(ANNOTATIONS.read_text(encoding="utf-8"))
        if page["page_info"]["image_path"] in pages
    ]
    assert len(truth) == len(pages), (len(truth), len(pages))
    (out / "truth.json").write_text(json.dumps(truth, ensure_ascii=False), encoding="utf-8")
    config = {
        "end2end_eval": {
            "metrics": {
                "text_block": {"metric": ["Edit_dist"]},
                "display_formula": {"metric": ["Edit_dist"], "cdm_workers": WORKERS},
                "table": {"metric": ["TEDS", "Edit_dist"], "teds_workers": WORKERS},
                "reading_order": {"metric": ["Edit_dist"]},
            },
            "dataset": {
                "dataset_name": "end2end_dataset",
                "ground_truth": {"data_path": str((out / "truth.json").resolve())},
                "prediction": {"data_path": str((out / "pred").resolve())},
                "match_method": "quick_match",
                "match_workers": WORKERS,
            },
        }
    }
    (out / "config.yaml").write_text(json.dumps(config), encoding="utf-8")  # JSON is YAML
    main = "import sys; from src.cli import main; main(['-c', sys.argv[1]])"
    with (out / "log").open("w", encoding="utf-8") as log:
        subprocess.run(
            [python, "-c", main, str((out / "config.yaml").resolve())],
            cwd=out,
            env={**os.environ, "PYTHONPATH": str(checkout)},
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )
    [result] = (out / "result").glob("*_metric_result.json")
    m = json.loads(result.read_text(encoding="utf-8"))

    def distance(part: str) -> float:
        return float(m[part]["all"]["Edit_dist"]["ALL_page_avg"])

    result_of_run = {
        "pages": len(pages),
        "text": distance("text_block"),
        "formula": distance("display_formula"),
        "order": distance("reading_order"),
        "teds": 100 * m["table"]["all"]["TEDS"]["all"],
        "run": str(run),
        "omnidocbench": commit_of(checkout),
        **provenance(),
    }
    (out / SCORE).write_text(json.dumps(result_of_run, indent=2), encoding="utf-8")
    shutil.rmtree(OUT / run.name, ignore_errors=True)
    out.rename(OUT / run.name)
    return result_of_run


def line(name: str, s: dict[str, Any]) -> str:
    return (
        f"{name}: {s['pages']} pages, edit distance text {s['text']:.4f}, "
        f"formula {s['formula']:.4f}, order {s['order']:.4f}; tables TEDS {s['teds']:.2f}"
    )


def main(runs: list[Path]) -> None:
    # everything that can be wrong is checked before any earlier result is replaced
    if not runs:
        sys.exit("usage: scripts/quality.py RUN... (see the top of this file)")
    checkout, python = evaluation()
    if len({run.name for run in runs}) < len(runs):
        sys.exit("two runs of one name")
    for run in runs:
        if found := problems(run):
            sys.exit(f"{run} is not reported: {found[0]}")
    pages = [pages_of(run) for run in runs]
    if any(p.keys() != pages[0].keys() for p in pages):
        sys.exit("the runs did not replay the same pages")
    if missing := [str(md) for of_run in pages for md in of_run.values() if not md.is_file()]:
        sys.exit(f"{len(missing)} pages have no Markdown, {missing[0]} the first")
    for run, of_run in zip(runs, pages, strict=True):
        print(line(run.name, score(run, of_run, checkout, python)), flush=True)
    scored = [
        line(path.parent.name, json.loads(path.read_text(encoding="utf-8")))
        for path in sorted(OUT.glob(f"[!.]*/{SCORE}"))
    ]
    SUMMARY.write_text("\n".join(scored) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main([Path(p) for p in sys.argv[1:]])

"""scripts/quality.py, with a stand-in for OmniDocBench's evaluation."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from subprocess import CompletedProcess

import pytest

import schedocr_bench

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "quality.py"

# scores each page by the length of its Markdown, so runs can be told apart
EVALUATION = """
import json
from pathlib import Path

def main(args):
    config = json.loads(Path(args[1]).read_text())["end2end_eval"]["dataset"]
    truth = json.loads(Path(config["ground_truth"]["data_path"]).read_text())
    pages = sorted(Path(config["prediction"]["data_path"]).iterdir())
    assert len(truth) == len(pages)
    x = sum(len(p.read_text()) for p in pages) / 100
    part = {"all": {"Edit_dist": {"ALL_page_avg": x}, "TEDS": {"all": x}}}
    parts = ("text_block", "display_formula", "reading_order", "table")
    Path("result").mkdir()
    Path("result/end2end_metric_result.json").write_text(json.dumps(dict.fromkeys(parts, part)))
"""


@pytest.fixture
def root(tmp_path: Path) -> Path:
    data = tmp_path / "data" / "omnidocbench"
    data.mkdir(parents=True)
    truth = [{"page_info": {"image_path": f"{name}.png"}} for name in "abc"]
    (data / "OmniDocBench.json").write_text(json.dumps(truth))
    (tmp_path / "evaluation" / "src").mkdir(parents=True)
    (tmp_path / "evaluation" / "src" / "cli.py").write_text(EVALUATION)
    jobs = [{"meta": {}}, {"job": "j0", "pages": [{"path": "a.png"}]},
            {"job": "j1", "pages": [{"path": "b.png"}, {"path": "a.png"}]}]  # fmt: skip
    (tmp_path / "trace.jsonl").write_text("".join(json.dumps(j) + "\n" for j in jobs))
    return tmp_path


def make_run(root: Path, name: str, text: str) -> Path:
    run = root / name
    for page in ("j0/a", "j1/b", "j1/a"):
        md = run / "pages" / f"{page}.md"
        md.parent.mkdir(parents=True, exist_ok=True)
        md.write_text(text)
    (run / "config.json").write_text(
        json.dumps({"watch_memory": False, "argv": ["cli.py", "replay", "trace.jsonl"]})
    )
    (run / "events.jsonl").write_text('{"ev": "run_end", "ts_ns": 1, "run_id": "r"}\n')
    (run / "client.json").write_text('{"ok": true}')
    return run


def quality(root: Path, *runs: str, **env: str | None) -> CompletedProcess[str]:
    code = Path(schedocr_bench.__file__).parents[1]
    environ = {
        **os.environ, "PYTHONPATH": str(code), "OMNIDOCBENCH": "evaluation",
        "OMNIDOCBENCH_PYTHON": sys.executable, **env,
    }  # fmt: skip
    given = {k: v for k, v in environ.items() if v is not None}
    return subprocess.run(
        [sys.executable, str(SCRIPT), *runs], capture_output=True, text=True, cwd=root, env=given
    )


def test_each_run_scored_adds_its_line_and_says_what_made_it(root: Path) -> None:
    make_run(root, "A", "x")
    make_run(root, "B", "xxx")
    done = quality(root, "A")
    assert done.returncode == 0, done.stderr
    assert quality(root, "B").returncode == 0
    a, b = (root / "results" / "quality.txt").read_text().splitlines()
    # two distinct pages, each scored once
    assert a.startswith("A: 2 pages, edit distance text 0.0200") and a.endswith("TEDS 2.00")
    assert b.startswith("B: 2 pages, edit distance text 0.0600")
    score = json.loads((root / "results" / "quality" / "B" / "score.json").read_text())
    assert score["run"] == "B" and score["argv"][1:] == ["B"]
    assert "commit" in score and "omnidocbench" in score


@pytest.mark.parametrize(
    ("runs", "env", "why"),
    [
        ([], {}, "usage"),
        (["A"], {"OMNIDOCBENCH_PYTHON": None}, "OMNIDOCBENCH_PYTHON is not set"),
        (["A"], {"OMNIDOCBENCH_PYTHON": "nowhere"}, "is not a python"),
        (["A"], {"OMNIDOCBENCH_PYTHON": "evaluation"}, "is not a python"),
        (["A"], {"OMNIDOCBENCH": "data"}, "is not a checkout"),
        (["A", "A"], {}, "two runs of one name"),
        (["A", "failed"], {}, "failed is not reported: the server exited with 1"),
        (["A", "short"], {}, "1 pages have no Markdown, short/pages/j1/b.md"),
    ],
)
def test_nothing_scored_before_is_lost_to_a_mistake(
    root: Path, runs: list[str], env: dict[str, str | None], why: str
) -> None:
    make_run(root, "A", "x")
    assert quality(root, "A").returncode == 0
    failed = make_run(root, "failed", "x")
    (failed / "verdict.json").write_text('{"recorded": ["the server exited with 1"]}')
    (make_run(root, "short", "x") / "pages" / "j1" / "b.md").unlink()
    results = root / "results"
    before = {p: p.read_bytes() for p in results.rglob("*") if p.is_file()}
    done = quality(root, *runs, **env)
    assert done.returncode == 1 and why in done.stderr
    assert {p: p.read_bytes() for p in results.rglob("*") if p.is_file()} == before


def test_an_evaluation_that_fails_leaves_the_earlier_score(root: Path) -> None:
    make_run(root, "A", "x")
    assert quality(root, "A").returncode == 0
    score = root / "results" / "quality" / "A" / "score.json"
    before = score.read_bytes()
    (root / "evaluation" / "src" / "cli.py").write_text("raise RuntimeError('no such module')")
    assert quality(root, "A").returncode != 0
    assert score.read_bytes() == before


def test_the_evaluation_s_commit_is_its_own(root: Path) -> None:
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-C"]

    def commit(folder: Path) -> str:
        subprocess.run(["git", "init", "-q", str(folder)], check=True)
        subprocess.run([*git, str(folder), "commit", "-q", "--allow-empty", "-m", "x"], check=True)
        head = [*git, str(folder), "rev-parse", "HEAD"]
        return subprocess.run(head, capture_output=True, text=True, check=True).stdout.strip()

    def recorded() -> str | None:
        assert quality(root, "A").returncode == 0
        path = root / "results" / "quality" / "A" / "score.json"
        return json.loads(path.read_text())["omnidocbench"]  # type: ignore[no-any-return]

    make_run(root, "A", "x")
    commit(root)  # a repository around it is not the evaluation's
    assert recorded() is None
    assert commit(root / "evaluation") == recorded()

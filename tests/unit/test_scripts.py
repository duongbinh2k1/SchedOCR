"""scripts/lib.sh: which earlier runs the experiment scripts reuse."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

LIB = Path(__file__).resolve().parents[2] / "scripts" / "lib.sh"
REPLAY = ["replay", "results/traces/e1_l02424.jsonl", "--policy", "P", "--budget-gib", "4"]


HEAD = subprocess.run(
    ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True, cwd=LIB.parent
).stdout.strip()


def same(run: Path, *command: str) -> bool:
    script = f'source "{LIB}"; same_command "$@"'
    done = subprocess.run(["bash", "-c", script, "lib", str(run), *command], capture_output=True)
    return done.returncode == 0


@pytest.mark.parametrize(
    ("recorded", "expected", "commit"),
    [
        (["cli.py", *REPLAY, "--out", "x"], True, HEAD),  # its --out does not matter
        (["cli.py", *REPLAY, "--out", "x", "--port", "8000"], True, HEAD),  # nor its port
        (["cli.py", *REPLAY, "--out", "x"], False, "0" * 40),  # older code
        (["cli.py", *REPLAY[:1], "results/traces/e1_l024.jsonl", *REPLAY[2:]], False, HEAD),
        (["cli.py", *REPLAY, "--set", "order=fifo"], False, HEAD),
        (["cli.py", "trace"], False, HEAD),  # not a replay
        (None, False, HEAD),  # no record
    ],
)
def test_a_run_is_reused_only_if_the_same_command_made_it(
    tmp_path: Path, recorded: list[str] | None, expected: bool, commit: str
) -> None:
    if recorded is not None:
        (tmp_path / "config.json").write_text(json.dumps({"argv": recorded, "commit": commit}))
    assert same(tmp_path, ".venv/bin/python", "-m", "schedocr_bench.cli", *REPLAY) is expected


def test_a_commit_that_changes_only_docs_keeps_the_runs(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    (repo / "scripts").mkdir(parents=True)
    (repo / "scripts" / "lib.sh").write_text(LIB.read_text())
    (repo / "docs").mkdir()
    (repo / "src").mkdir()

    def commit(path: str, text: str) -> str:
        (repo / path).write_text(text)
        git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t"]
        subprocess.run([*git, "add", "-A"], check=True)
        subprocess.run([*git, "commit", "-qm", path], check=True)
        out = subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True)
        return out.stdout.strip()

    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    first = commit("src/a.py", "x = 1\n")
    run = tmp_path / "run"
    run.mkdir()
    (run / "config.json").write_text(json.dumps({"argv": ["cli.py", *REPLAY], "commit": first}))

    def same_here() -> bool:
        script = f'source "{repo}/scripts/lib.sh"; same_command "$@"'
        args = ["bash", "-c", script, "lib", str(run), "python", *REPLAY]
        return subprocess.run(args, capture_output=True).returncode == 0

    commit("docs/notes.md", "results\n")
    assert same_here()  # docs only: the run stands
    record = json.loads((run / "config.json").read_text())
    (run / "config.json").write_text(json.dumps({**record, "dirty": True}))
    assert not same_here()  # made with uncommitted changes: unknown code
    (run / "config.json").write_text(json.dumps(record))
    commit("src/a.py", "x = 2\n")
    assert not same_here()  # other code: run again


def test_a_run_does_not_start_on_uncommitted_code(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    (repo / "scripts").mkdir(parents=True)
    (repo / "scripts" / "lib.sh").write_text(LIB.read_text())
    git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run([*git, "add", "-A"], check=True)
    subprocess.run([*git, "commit", "-qm", "lib"], check=True)

    def run_once() -> subprocess.CompletedProcess[str]:
        script = f'source "{repo}/scripts/lib.sh"; run e0 x 1 true'
        return subprocess.run(["bash", "-c", script], capture_output=True, text=True)

    (repo / "docs").mkdir()
    (repo / "docs" / "notes.md").write_text("draft\n")
    assert run_once().returncode == 0  # docs do not hold a run back
    (repo / "scripts" / "e9.sh").write_text("# new\n")
    done = run_once()
    assert done.returncode == 1 and "uncommitted changes to the code" in done.stderr

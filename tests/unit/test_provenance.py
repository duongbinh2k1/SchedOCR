"""What produced a result, and where a run keeps it."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from schedocr_bench import provenance as module
from schedocr_bench import rundir
from schedocr_bench.provenance import provenance, same_code


def test_provenance_names_the_commit_and_command() -> None:
    p = provenance()
    assert p["commit"] and len(p["commit"]) == 40 and isinstance(p["argv"], list)
    assert p["packages"]["numpy"] and set(p["packages"]) >= {"paddlepaddle-gpu", "paddlex"}
    import cv2  # two packages provide it: the version is that of the module in use

    assert p["packages"]["cv2"] == cv2.__version__


def test_provenance_counts_code_changes_not_docs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    git = ["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.py").write_text("x = 1\n")
    subprocess.run([*git, "add", "-A"], check=True)
    subprocess.run([*git, "commit", "-qm", "a"], check=True)
    monkeypatch.setattr(module, "HERE", tmp_path / "src")
    (tmp_path / "notes.md").write_text("draft\n")
    assert module.provenance()["dirty"] is False  # docs do not make a run's code unknown
    (tmp_path / "src" / "a.py").write_text("x = 2\n")
    assert module.provenance()["dirty"] is True


def test_code_is_the_same_until_a_commit_changes_it() -> None:
    head = str(provenance()["commit"])
    assert same_code(head) and same_code(head, head)
    assert not same_code("0" * 40)  # a commit git does not know


def test_an_overwrite_leaves_nothing_of_the_run_before(tmp_path: Path) -> None:
    named = {v for k, v in vars(rundir).items() if k.isupper() and k not in ("FILES", "PAGES")}
    assert named == set(rundir.FILES)  # a file the directory has a name for is cleared too
    for name in rundir.FILES:
        (tmp_path / name).write_text("old")
    with pytest.raises(FileExistsError, match="already holds a run"):
        rundir.prepare(tmp_path, overwrite=False)
    rundir.prepare(tmp_path, overwrite=True)
    assert not list(tmp_path.iterdir())


def test_what_a_command_line_says_about_a_run() -> None:
    argv = ["cli.py", "replay", "t.jsonl", "--out", "o", "--policy", "P", "--port", "8000"]
    assert rundir.replayed(argv) == ["t.jsonl", "--policy", "P"]
    assert rundir.trace_of({"argv": argv}) == "t.jsonl"
    assert rundir.replayed(["cli.py", "trace", "t.jsonl"]) == []
    assert rundir.trace_of({}) is None

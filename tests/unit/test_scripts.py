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

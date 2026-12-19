"""scripts/lib.sh: which earlier runs the experiment scripts reuse."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

LIB = Path(__file__).resolve().parents[2] / "scripts" / "lib.sh"
REPLAY = ["replay", "results/traces/e1_l02424.jsonl", "--baseline", "P", "--budget-gib", "4"]


def same(run: Path, *command: str) -> bool:
    script = f'source "{LIB}"; same_command "$@"'
    done = subprocess.run(["bash", "-c", script, "lib", str(run), *command], capture_output=True)
    return done.returncode == 0


@pytest.mark.parametrize(
    ("recorded", "expected"),
    [
        (["cli.py", *REPLAY, "--out", "x"], True),  # its --out does not matter
        (["cli.py", *REPLAY[:1], "results/traces/e1_l024.jsonl", *REPLAY[2:]], False),
        (["cli.py", *REPLAY, "--set", "order=fifo"], False),
        (["cli.py", "trace"], False),  # not a replay
        (None, False),  # no record
    ],
)
def test_a_run_is_reused_only_if_the_same_command_made_it(
    tmp_path: Path, recorded: list[str] | None, expected: bool
) -> None:
    if recorded is not None:
        (tmp_path / "config.json").write_text(json.dumps({"argv": recorded}))
    assert same(tmp_path, ".venv/bin/python", "-m", "schedocr_bench.cli", *REPLAY) is expected

"""Children end with their node, even when the node is killed at once."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from schedocr.lifecycle import time_limit

# A "node" that starts a child (the way workers start: spawn, daemon) and prints its pid,
# then waits to be killed.
NODE = """
import multiprocessing as mp, sys, time
from schedocr.lifecycle import exit_with_parent

def child():
    exit_with_parent(check_every_s=0.05)
    time.sleep(60)

if __name__ == "__main__":
    p = mp.get_context("spawn").Process(target=child, daemon=True)
    p.start()
    print(p.pid, flush=True)
    time.sleep(60)
"""


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    with open(f"/proc/{pid}/stat") as f:  # a zombie is dead
        return f.read().split()[2] != "Z"


def test_a_child_exits_when_its_node_is_killed(tmp_path: Path) -> None:
    script = tmp_path / "node.py"
    script.write_text(NODE)
    node = subprocess.Popen([sys.executable, str(script)], stdout=subprocess.PIPE, text=True)
    assert node.stdout is not None
    child = int(node.stdout.readline())
    assert alive(child)
    node.send_signal(signal.SIGKILL)
    node.wait()
    deadline = time.monotonic() + 5
    while alive(child) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not alive(child)


def test_a_child_process_logs_in_the_server_s_format() -> None:
    import re

    code = (
        "import logging; from schedocr.lifecycle import start_child; start_child(); "
        "logging.getLogger('schedocr.worker').warning('gone')"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    iso = r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}[+-]\d\d:\d\d"
    assert re.fullmatch(rf"{iso} WARNING schedocr\.worker gone\n", done.stderr)


def test_a_process_without_stderr_can_be_given_a_time_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys, "stderr", None)  # as after 2>&-
    with time_limit(60):
        pass

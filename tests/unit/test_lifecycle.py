"""Children end with their node, even when the node is killed at once."""

from __future__ import annotations

import logging
import multiprocessing
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from schedocr import timeouts
from schedocr.lifecycle import end, time_limit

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


def _ignore_terminate(ready: str) -> None:
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    Path(ready).touch()
    time.sleep(60)


def _leave_a_child(pid: str) -> None:
    child = subprocess.Popen(["sleep", "60"], close_fds=False)
    Path(pid).write_text(str(child.pid))
    time.sleep(60)


def test_a_child_is_ended_whatever_it_does(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(timeouts, "EXIT_S", 0.5)
    spawn = multiprocessing.get_context("spawn")
    ready = tmp_path / "ready"
    stubborn = spawn.Process(target=_ignore_terminate, args=(str(ready),), daemon=True)
    stubborn.start()
    while not ready.exists():
        time.sleep(0.02)
    end(stubborn)
    assert stubborn.exitcode == -signal.SIGKILL
    # one whose own child lives on, and holds what it was given
    pid = tmp_path / "pid"
    parent = spawn.Process(target=_leave_a_child, args=(str(pid),), daemon=True)
    parent.start()
    while not (pid.exists() and pid.read_text()):
        time.sleep(0.02)
    with caplog.at_level(logging.ERROR, "schedocr"):
        end(parent)
    os.kill(int(pid.read_text()), signal.SIGKILL)
    assert not caplog.records
    # one that has exited, its status collected by another thread: not said to be stuck
    gone = spawn.Process(target=int, daemon=True)
    gone.start()
    assert gone.pid is not None
    os.waitpid(gone.pid, 0)
    with caplog.at_level(logging.ERROR, "schedocr"):
        end(gone)
    assert not caplog.records

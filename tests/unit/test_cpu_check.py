"""Whether other programs left the machine to a run (D-27)."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

from schedocr_bench import cpu_check
from schedocr_bench.cpu_check import CpuCheck, CpuWatch, Sample, wait_until_quiet
from schedocr_bench.verdict import Outcome, outcome, problems, write_verdict


@pytest.mark.parametrize(
    ("sampled", "above", "ok"),
    [(1000, 60, True), (1000, 61, False), (900, 0, True), (899, 0, False)],
)
def test_a_run_is_disturbed_after_a_minute_or_when_not_watched(
    sampled: float, above: float, ok: bool
) -> None:
    assert CpuCheck(1000, sampled, above, 0.0).ok is ok


def test_a_run_s_check_is_written_when_it_ends_and_decides_whether_it_is_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cpu_check, "PERIOD_S", 0.02)
    monkeypatch.setattr(cpu_check, "LIMIT_S", 0.05)
    for limit, disturbed in ((1e9, False), (-1e9, True)):  # any use is above the second
        monkeypatch.setattr(cpu_check, "LIMIT_CORES", limit)
        with CpuWatch(tmp_path):
            time.sleep(0.2)
        check = json.loads((tmp_path / "cpu.json").read_text())
        assert check["sampled_s"] == pytest.approx(check["watched_s"], abs=0.05)
        found = write_verdict(tmp_path)
        assert any("cpu.json" in p for p in found) is disturbed is not check["ok"]
        assert (outcome(tmp_path) == Outcome.DISTURBED) is disturbed
    (tmp_path / "cpu.json").write_text('{"ok": tr')  # cut short: not known to be undisturbed
    assert any("cpu.json" in p for p in problems(tmp_path))
    (tmp_path / "cpu.json").unlink()  # the runs of E0-E3 have none
    assert not any("cpu.json" in p for p in problems(tmp_path))


def test_a_watch_that_fails_says_why_and_the_run_goes_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(wait: object) -> Iterator[Sample]:
        yield 1.0, 0.5
        raise OSError("no /proc")

    monkeypatch.setattr(cpu_check, "samples", broken)
    with CpuWatch(tmp_path):
        time.sleep(0.05)
    check = json.loads((tmp_path / "cpu.json").read_text())
    assert check["sampler_error"] == "OSError('no /proc')"


def test_a_program_whose_name_is_cut_inside_a_character_is_counted(tmp_path: Path) -> None:
    program = tmp_path / "đọc-tài-liệu"  # the kernel keeps 15 bytes of it
    shutil.copy2("/bin/sleep", program)
    other = subprocess.Popen([str(program), "30"])
    try:
        time.sleep(0.1)
        with pytest.raises(UnicodeDecodeError):
            Path(f"/proc/{other.pid}/stat").read_text()
        assert cpu_check.tree_ticks(os.getpid()) > 0
    finally:
        other.kill()
        other.wait()


def test_idle_time_is_not_use(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    stat = tmp_path / "stat"  # user nice system idle iowait irq softirq steal guest guest_nice
    stat.write_text("cpu  1 2 4 8 16 32 64 128 256 512\ncpu0 9 9 9 9 9 9 9 9 9 9\n")
    monkeypatch.setattr(cpu_check, "Path", lambda path: {"/proc/stat": stat}[path])
    assert cpu_check.machine_ticks() == 1 + 2 + 4 + 32 + 64


def test_the_machine_is_quiet_after_two_minutes_without_other_programs() -> None:
    use = [0.1] * 11 + [9.0, 9.0] + [0.1] * 20  # 110 s quiet, a disturbance, then quiet
    readings = iter([(10.0, cores) for cores in use])
    said: list[str] = []
    wait_until_quiet(lambda: 0, 100, said.append, readings)
    assert len(list(readings)) == 8  # it took 12 more after the disturbance
    assert len(said) == 1 and "9.0 cores" in said[0]


def test_a_gpu_in_use_is_not_quiet() -> None:
    used = iter([500 << 20] * 5 + [0] * 20)
    readings: list[Sample] = [(10.0, 0.0)] * 25
    left = iter(readings)
    said: list[str] = []
    wait_until_quiet(lambda: next(used), 100 << 20, said.append, left)
    assert len(list(left)) == 25 - 5 - 12 and "500 MiB" in said[0]


def test_a_program_s_own_cpu_time_includes_children_that_ended() -> None:
    burn = "import time\nwhile time.process_time() < 0.5: pass"
    before = cpu_check.tree_ticks(os.getpid())
    subprocess.run([sys.executable, "-c", burn], check=True)
    used = cpu_check.tree_ticks(os.getpid()) - before
    assert used >= 0.4 * os.sysconf("SC_CLK_TCK")  # the kernel's count is a few ticks off

"""CPU used by programs other than an experiment, so a disturbed run can be told from its log
alone (D-27).

    python3 scripts/other_cpu.py sample LOG PID   # until PID ends: one line every 10 s
    python3 scripts/other_cpu.py check LOG RUN... # per run: seconds above the limit
    python3 scripts/other_cpu.py quiet PID        # returns once others were below it for 2 min

Others = all CPU time of the machine less that of PID and its descendants, ended ones included
(a parent that waited for a child holds the child's time). Under WSL2 "the machine" is the
Linux side: what Windows programs use is not seen.
"""

from __future__ import annotations

import os
import sys
import time
from collections.abc import Iterable, Iterator
from pathlib import Path

PERIOD_S = 10
LIMIT_CORES = 2.0
LIMIT_S = 60
QUIET_S = 120


def machine_ticks() -> int:
    fields = Path("/proc/stat").read_text().split("\n", 1)[0].split()[1:9]
    user, nice, system, _idle, _iowait, irq, softirq, _steal = map(int, fields)
    return user + nice + system + irq + softirq


def tree_ticks(root: int) -> int | None:
    """Of ``root`` and its living descendants, with the children each has waited for; None if
    ``root`` has ended."""
    parent: dict[int, int] = {}
    ticks: dict[int, int] = {}
    for d in Path("/proc").iterdir():
        if not d.name.isdigit():
            continue
        try:
            stat = (d / "stat").read_text()
        except OSError:
            continue  # it ended meanwhile
        fields = stat.rpartition(")")[2].split()
        if int(d.name) == root and fields[0] == "Z":
            return None  # ended, not yet waited for
        parent[int(d.name)] = int(fields[1])
        ticks[int(d.name)] = sum(map(int, fields[11:15]))
    if root not in ticks:
        return None
    total = 0
    for pid, used in ticks.items():
        at = pid
        while at not in (root, 0) and at in parent:
            at = parent[at]
        total += used if at == root else 0
    return total


def samples_of(root: int) -> Iterator[tuple[float, float, float]]:
    """Until ``root`` ends, every PERIOD_S: from when, to when, cores others used."""
    hz = os.sysconf("SC_CLK_TCK")
    last, machine, own = time.time(), machine_ticks(), tree_ticks(root)
    while own is not None:
        time.sleep(PERIOD_S)
        now, machine_now, own_now = time.time(), machine_ticks(), tree_ticks(root)
        if own_now is None:
            return
        yield last, now, ((machine_now - machine) - (own_now - own)) / hz / (now - last)
        last, machine, own = now, machine_now, own_now


def sample(log: Path, root: int) -> None:
    with log.open("a", encoding="utf-8") as f:
        for start, end, cores in samples_of(root):
            f.write(f"{start:.1f} {end:.1f} {cores:.2f}\n")
            f.flush()


def wait_until_quiet(samples: Iterable[tuple[float, float, float]]) -> None:
    quiet_s = 0.0
    for start, end, cores in samples:
        quiet_s = quiet_s + end - start if cores <= LIMIT_CORES else 0.0
        if quiet_s >= QUIET_S:
            return


def disturbed_s(samples: list[tuple[float, float, float]], start: float, end: float) -> float:
    """Seconds of ``start``..``end`` in which others used more than LIMIT_CORES."""
    return sum(
        max(0.0, min(b, end) - max(a, start)) for a, b, cores in samples if cores > LIMIT_CORES
    )


def covered_s(samples: list[tuple[float, float, float]], start: float, end: float) -> float:
    return sum(max(0.0, min(b, end) - max(a, start)) for a, b, _ in samples)


def check(log: Path, runs: list[Path]) -> int:
    samples = []
    for line in log.read_text(encoding="utf-8").splitlines():
        a, b, cores = map(float, line.split())
        samples.append((a, b, cores))
    bad = 0
    for run in runs:
        try:
            start = (run / "nvidia-smi.before.txt").stat().st_mtime  # before the server starts
            end = (run / "events.jsonl").stat().st_mtime  # its last event
        except FileNotFoundError as e:
            print(f"{run.name}: no {Path(e.filename).name}: RUN AGAIN")
            bad += 1
            continue
        above, seen = disturbed_s(samples, start, end), covered_s(samples, start, end)
        ok = above <= LIMIT_S and seen >= 0.9 * (end - start)
        bad += not ok
        print(
            f"{run.name}: others above {LIMIT_CORES:g} cores for {above:.0f} s of "
            f"{end - start:.0f} s ({seen:.0f} s sampled): {'ok' if ok else 'RUN AGAIN'}"
        )
    return 1 if bad else 0


if __name__ == "__main__":
    if sys.argv[1] == "sample":
        sample(Path(sys.argv[2]), int(sys.argv[3]))
    elif sys.argv[1] == "quiet":
        wait_until_quiet(samples_of(int(sys.argv[2])))
    else:
        sys.exit(check(Path(sys.argv[2]), [Path(p) for p in sys.argv[3:]]))

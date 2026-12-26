"""The check that a run had the machine to itself (04-experiments §4.1): other programs may use more
than LIMIT_CORES for at most LIMIT_S in all.

Their CPU time is the machine's less that of the run's process and its descendants. Under WSL2 the
machine is the Linux side: Windows programs are not seen.
"""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from types import TracebackType
from typing import Any

from schedocr_bench import rundir

PERIOD_S = 10.0
LIMIT_CORES = 2.0
LIMIT_S = 60.0
QUIET_S = 120.0
MIN_SAMPLED_SHARE = 0.9  # of the run's time

Sample = tuple[float, float]  # seconds, and the cores others used in them


def machine_ticks() -> int:
    fields = Path("/proc/stat").read_text().split("\n", 1)[0].split()[1:9]
    user, nice, system, _idle, _iowait, irq, softirq, _steal = map(int, fields)
    return user + nice + system + irq + softirq


def tree_ticks(root: int) -> int:
    """Of ``root`` and its living descendants, with the ended children each has waited for."""
    parent: dict[int, int] = {}
    ticks: dict[int, int] = {}
    for d in Path("/proc").iterdir():
        if not d.name.isdigit():
            continue
        try:
            # a program's name may be cut in the middle of a character
            stat = (d / "stat").read_text(errors="replace")
        except OSError:
            continue  # it ended meanwhile
        fields = stat.rpartition(")")[2].split()
        parent[int(d.name)] = int(fields[1])
        ticks[int(d.name)] = sum(map(int, fields[11:15]))
    total = 0
    for pid, used in ticks.items():
        at = pid
        while at not in (root, 0) and at in parent:
            at = parent[at]
        total += used if at == root else 0
    return total


def samples(wait: Callable[[float], object] = time.sleep) -> Iterator[Sample]:
    """A sample every PERIOD_S of all programs but this process and its children. ``wait`` may
    return early to end a period."""
    hz = os.sysconf("SC_CLK_TCK")
    last, machine, own = time.monotonic(), machine_ticks(), tree_ticks(os.getpid())
    while True:
        wait(PERIOD_S)
        now, machine_now, own_now = time.monotonic(), machine_ticks(), tree_ticks(os.getpid())
        yield now - last, ((machine_now - machine) - (own_now - own)) / hz / (now - last)
        last, machine, own = now, machine_now, own_now


def wait_until_quiet(
    gpu_used: Callable[[], int],
    gpu_limit: int,
    say: Callable[[str], None],
    readings: Iterable[Sample] | None = None,
) -> None:
    """Return once other programs kept to LIMIT_CORES, and all to ``gpu_limit`` bytes of the GPU,
    for QUIET_S on end."""
    quiet_s = 0.0
    held_up = False
    for seconds, cores in samples() if readings is None else readings:
        used = gpu_used()
        if cores <= LIMIT_CORES and used <= gpu_limit:
            quiet_s += seconds
            held_up = False
            if quiet_s >= QUIET_S:
                return
            continue
        quiet_s = 0.0
        if not held_up:  # said once per disturbance
            say(f"not yet: others use {cores:.1f} cores and {used >> 20} MiB of the GPU")
        held_up = True


@dataclass(frozen=True, slots=True)
class CpuCheck:
    watched_s: float
    sampled_s: float
    above_s: float  # others used more than LIMIT_CORES for this long
    most_cores: float  # their highest use over one sample
    sampler_error: str | None = None

    @property
    def ok(self) -> bool:
        return self.above_s <= LIMIT_S and self.sampled_s >= MIN_SAMPLED_SHARE * self.watched_s

    def as_dict(self) -> dict[str, Any]:
        return {**asdict(self), "limit_cores": LIMIT_CORES, "limit_s": LIMIT_S, "ok": self.ok}


class CpuWatch:
    """Samples other programs' CPU use while the ``with`` block runs, then writes the check."""

    def __init__(self, out: Path) -> None:
        self._out = out
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._sample, name="cpu-watch", daemon=True)
        self._seen: list[Sample] = []
        self._error: str | None = None
        self._started = 0.0

    def __enter__(self) -> CpuWatch:
        self._started = time.monotonic()
        self._thread.start()
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        self._stop.set()
        self._thread.join()
        check = CpuCheck(
            watched_s=time.monotonic() - self._started,
            sampled_s=sum(s for s, _ in self._seen),
            above_s=sum(s for s, cores in self._seen if cores > LIMIT_CORES),
            # the last sample may be too short to tell
            most_cores=max((cores for s, cores in self._seen if s >= 1), default=0.0),
            sampler_error=self._error,
        )
        rundir.write(self._out, rundir.CPU, check.as_dict())

    def _sample(self) -> None:
        try:
            for sample in samples(self._stop.wait):
                self._seen.append(sample)
                if self._stop.is_set():
                    return
        except Exception as e:  # the run goes on, no longer watched
            self._error = repr(e)

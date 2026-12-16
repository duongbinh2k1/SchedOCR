"""Units: time is int nanoseconds, memory is int bytes. Convert only at the edges."""

from __future__ import annotations

NS_PER_S = 1_000_000_000
MIB = 1024**2
GIB = 1024**3


def gib_to_bytes(gib: float) -> int:
    return round(gib * GIB)

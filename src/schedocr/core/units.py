"""Units: time is int nanoseconds, memory is int bytes. Convert only at the edges."""

from __future__ import annotations

NS_PER_MS = 1_000_000
NS_PER_S = 1_000_000_000
MIB = 1024**2
GIB = 1024**3


def seconds_to_ns(seconds: float) -> int:
    return round(seconds * NS_PER_S)


def ns_to_seconds(ns: int) -> float:
    return ns / NS_PER_S


def gib_to_bytes(gib: float) -> int:
    return round(gib * GIB)


def bytes_to_gib(n: int) -> float:
    return n / GIB

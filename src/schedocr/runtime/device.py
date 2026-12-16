"""Device memory as NVML reports it, for runtimes whose own statistics are not usable.

On WSL2 NVML has no per-process numbers, only device totals: a reading relative to a
baseline is a worker's footprint only while it is the sole GPU process.
"""

from __future__ import annotations

from collections.abc import Callable

ReadUsed = Callable[[], int]


def nvml_used(device_index: int = 0) -> ReadUsed:
    """A function returning the bytes in use on the device."""
    import pynvml

    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)

    def read() -> int:
        return int(pynvml.nvmlDeviceGetMemoryInfo(handle).used)

    return read

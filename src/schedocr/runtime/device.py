"""The GPU as NVML reports it: its name, and its memory in use, for runtimes whose own
statistics are not usable.

On WSL2 NVML has no per-process numbers, only device totals: a reading relative to a
baseline is a worker's footprint only while it is the sole GPU process.
"""

from __future__ import annotations

from collections.abc import Callable

from schedocr.core.units import GIB

ReadUsed = Callable[[], int]


def gpu_label(device_index: int = 0) -> str | None:
    """The GPU's name as profiles record it, such as "RTX 5060 Ti 16GB"; None if NVML cannot
    tell (no NVIDIA driver)."""
    import pynvml

    try:
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)
        name = str(pynvml.nvmlDeviceGetName(handle))
        total = int(pynvml.nvmlDeviceGetMemoryInfo(handle).total)
    except pynvml.NVMLError:
        return None
    return f"{name.removeprefix('NVIDIA ').removeprefix('GeForce ')} {round(total / GIB)}GB"


def nvml_used(device_index: int = 0) -> ReadUsed:
    """A function returning the bytes in use on the device."""
    import pynvml

    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)

    def read() -> int:
        return int(pynvml.nvmlDeviceGetMemoryInfo(handle).used)

    return read

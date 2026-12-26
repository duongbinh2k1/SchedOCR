"""The GPU's name and memory in use, from NVML. On WSL2 it has only device totals: a reading is a
worker's footprint only while it is the sole GPU process."""

from __future__ import annotations

from collections.abc import Callable

from schedocr.core.units import GIB

ReadUsed = Callable[[], int]


def gpu_label(device_index: int = 0) -> str | None:
    """The GPU's name as in profiles ("RTX 5060 Ti 16GB"); None if NVML cannot tell."""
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
    import pynvml

    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)

    def read() -> int:
        return int(pynvml.nvmlDeviceGetMemoryInfo(handle).used)

    return read

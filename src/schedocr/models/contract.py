"""The contract every adapter must pass before a model may be used (03-design §3.12). The checks
return the problems found. Run them in a process of their own: a runtime's budget is set once
per process."""

from __future__ import annotations

from collections.abc import Sequence

from schedocr.core.contracts import TaskInput, check_output
from schedocr.core.errors import OutOfMemory
from schedocr.core.units import MIB
from schedocr.models.base import ModelAdapter
from schedocr.runtime.base import Runtime

# Device memory a second load/unload cycle may add over the first (allocator bookkeeping).
LEAK_TOLERANCE_BYTES = 64 * MIB


def check_adapter(
    adapter: ModelAdapter, runtime: Runtime, inputs: Sequence[TaskInput]
) -> list[str]:
    """Load, run ``inputs`` as one batch, check the outputs, unload; then load and unload again.
    Leaks are measured from the first unload, as the first load also creates what stays for the
    process (CUDA context, library handles)."""
    problems: list[str] = []
    adapter.load(runtime)
    spec = adapter.spec
    if len(inputs) > spec.max_batch:
        problems.append(f"{len(inputs)} inputs exceed max_batch {spec.max_batch}")
    runtime.reset_peak()
    outputs = adapter.run(inputs)
    if len(outputs) != len(inputs):
        problems.append(f"{len(inputs)} inputs gave {len(outputs)} outputs")
    for i, out in enumerate(outputs):
        try:
            check_output(adapter.kind, out)
        except TypeError as e:
            problems.append(f"output {i}: {e}")
            continue
        if out.output_tokens < 0 or (out.output_tokens and not spec.autoregressive):
            problems.append(
                f"output {i}: output_tokens {out.output_tokens} for a model declared "
                f"autoregressive={spec.autoregressive}"
            )
    stats = runtime.memory_stats()
    # the allocator's own peak: the device reading includes the context
    if stats.limit_bytes is not None and stats.reserved_peak_bytes > stats.limit_bytes:
        problems.append(
            f"allocator peak {stats.reserved_peak_bytes} B exceeds the limit {stats.limit_bytes} B"
        )
    adapter.unload()
    runtime.release()
    after_first = runtime.memory_stats().used_bytes
    adapter.load(runtime)
    adapter.unload()
    runtime.release()
    leaked = runtime.memory_stats().used_bytes - after_first
    if leaked > LEAK_TOLERANCE_BYTES:
        problems.append(f"a load/unload cycle left {leaked // MIB} MiB more on the device")
    return problems


def check_oom_recovery(
    adapter: ModelAdapter,
    runtime: Runtime,
    too_big: Sequence[TaskInput],
    small: Sequence[TaskInput],
) -> list[str]:
    """``too_big`` must raise OutOfMemory under the runtime's budget; ``small`` must run after."""
    problems: list[str] = []
    adapter.load(runtime)
    try:
        adapter.run(too_big)
        problems.append("the oversized batch ran: no OutOfMemory under this budget")
    except OutOfMemory:
        pass
    # after the except block: until it ends, the traceback keeps the half-built batch alive
    runtime.release()
    try:
        if len(adapter.run(small)) != len(small):
            problems.append("after an OOM the model returned the wrong number of outputs")
    except Exception as e:
        problems.append(f"after an OOM the model failed: {type(e).__name__}: {e}")
    adapter.unload()
    runtime.release()
    return problems

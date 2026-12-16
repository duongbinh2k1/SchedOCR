# 3. Design

Sections marked **[new]** are outlines, to be designed in detail when implemented.

## 3.1. Planner interface (sans-I/O)

```python
class Planner:
    def __init__(self, workflow, profiles, use, workers: Sequence[WorkerSpec], policies: Policies)
    def submit(self, job: Job, now_ns: int) -> bool             # False: rejected by admission (§3.9)
    def on_result(self, result: Result, now_ns: int) -> None
    def step(self, now_ns: int) -> list[Command]                # one command per idle worker
    def take_ready(self) -> list[PageOutputs]                   # pages whose tasks are all done
    def extend_page(self, page_id, requests: Sequence[TaskRequest], now_ns) -> None   # assembly needs more
    def complete_page(self, page_id, now_ns) -> None             # assembled: the page is done
    def fail_job(self, job_id, reason, now_ns) -> None
    def take_events(self) -> list[Event]                        # for the event log
```

- Inputs are events with explicit timestamps; the planner never reads a clock, so a run can be replayed from its event log in tests.
- Policies are strategies composed per run (`planner/policies.py`): `Ordering.key(task, job, page)` / `choose(heads, switch_ns)`, `Batching.window(model, cap)` / `select(model, candidates, room, oom)`, `Residency.preload(worker, models)` / `victim(worker, keep, next_use)`, and `OomHandling` (caps, input floors, activation scale). A switch value names one implementation; baselines name a combination (`B0` = fifo + fixed + all + basic, `B1` = fifo + fixed + lru + basic, `P` = edf + memory + lookahead + recover). New policies are new classes in the tables, not branches in the planner.
- `step` lets the ordering choose, for each idle worker, among the kinds with work that it may run; if the model is not resident it loads it (or evicts the residency policy's victim first). Batching then selects the batch from a window at the front of the kind's queue; if the head alone is not expected to fit the free memory, the residency policy's victim is evicted first, and with nothing left to evict the head runs alone anyway (OOM handling decides what a failure means). If the model can never fit (nothing may be evicted), the head's job fails with the reason instead of the planner stalling.
- Commands: `Load(worker, model)`, `Evict(worker, model)`, `Run(worker, model, tasks)`. A worker runs one command at a time.
- Results: `Loaded(weights_bytes, timing)`, `Evicted(timing)`, `RunDone(outputs, timing, peak_bytes, reserved_peak_bytes)`, `RunOom(tasks)`, `WorkerDied(reason)`. `RunOom` carries no memory figure: the planner knows what it expected to be free from its own accounting.
- Children of a finished task (regions from layout, lines from det) are created through the workflow (§3.12); the planner tracks the page DAG without encoding the pipeline.

## 3.2. State

- Per job: pages, deadline, pages left.
- Per page: tasks outstanding by kind, results gathered so far.
- Per kind: ready queue.
- Per worker: budget, resident models, running command, kinds it may run (placement). Resident memory is counted with the **profiled** weights: the weights a worker reports right after a load are logged only, since device readings lag on WSL2.
- Learned: fan-out per (parent kind, child kind); per-input memory floors after OOM; per-kind batch-time and per-task-time averages; output-length model (§3.8).

## 3.3. Cost model

Per model, linear in the batch:

- weights: `weights_bytes`; load time `load_ns`;
- activations: `act_base + act_per_item × n + act_per_px × padded_px`;
- run time: `run_base + run_per_item × n + run_per_px × padded_px + run_per_out × max_out`.

`padded_px` follows the model's resize rule (e.g. text lines to height 48, padded to the widest line in the batch). `max_out` is the longest output in the batch (tokens), which dominates autoregressive models. Coefficients come from a profiling run, then calibrated on real runs. Profiles are versioned YAML files; a run records which one it used.

**Profiling tool** (`schedocr profile`, `profiling/`). One worker on a fresh runtime, on the worker's own code path:

1. *Inputs*: real pages in a random order (fixed seed), taken 10 at a time until at least 30 are read and every kind has at least 24 inputs (tables are rare); the root models run on them and the workflow's children give the crops and lines each later kind receives in production.
2. *Load cost*: load/evict cycles; weights = settled device memory after the load minus before.
3. *Run cost*: about 18 batches spread over the batch sizes up to the adapter's `max_batch`, each of similar-size inputs, taken across the size range; each shape once to warm up, then repeated. Time is the worker's compute time; activation = settled device memory right after the run minus before it (the allocator keeps what the run reserved until released, so no sampling during the run is needed). Batches that hit OOM are recorded and left out of the fit.
4. *Fit*: non-negative least squares on relative error (weights 1/cost: costs span orders of magnitude, and plain squared error lets the largest batch decide the fit) over `base, per_item, per_px` (+ `per_out` when `spec.autoregressive`), exhaustive over term subsets; reported with the median relative error (R² misleads when a cost barely varies, e.g. detection on pages resized to one size). The profile's `max_batch` is the largest size that still raises throughput by ≥ 5 % *according to the fitted cost* for a typical input: raw samples differ in inputs, and a batch's longest output grows with its size, which would hide the gain of batching a decoder.
5. *Context*: device memory the worker holds with no model loaded after it has run models (CUDA context, kernels).

The raw samples are written next to the profile (`<profile>.samples.jsonl`), so a profile can be inspected without the GPU.

Memory comes from NVML (Paddle's counters miss predictor memory); readings settle 0.5 s because NVML lags on WSL2. Profiling runs under a 12 GiB allocator limit, so an oversized batch fails with OOM instead of spilling to system memory.

## 3.4. Ordering: EDF

- Deadline per job = arrival + 10 s + 5 s × pages.
- Among ready tasks of a kind, the planner takes them in order of their job's deadline (ties: arrival).
- The kind to run next on an idle worker is the one holding the task with the earliest deadline among the kinds that worker may run, preferring a resident model when deadlines are close: a resident kind whose head deadline is within the load time of the earliest head's model wins.
- Why not group all pages of a kind across jobs: it saves model switches but makes short jobs wait behind long ones.

## 3.5. Batching: memory-aware

- The head of the queue always leads the batch. Mates come from a window of 4 × `max_batch` tasks at the front of the queue, closest resized area first (padding waste is real memory and time), added while the activation estimate × the model's learned scale fits the worker's free budget (budget − context − resident weights), up to `max_batch` and the OOM cap.
- An input with a floor (§3.7) runs alone, and only with more free memory than its floor.

## 3.6. Residency

- Load on demand when the chosen kind is not resident.
- If the budget is short, evict the resident model needed furthest in the future (Belady-like lookahead), never one with a running batch. A model's next use is its kind's queue head; with an empty queue, the earliest queued or running task of a kind seen to create its kind (edges between kinds are learned from finished tasks); with neither, no known need, and such models go first. Ties go to the larger model.

## 3.7. OOM recovery

`oom=basic` (B0, B1): a batch OOM requeues the batch and halves the model's batch cap for the rest of the run; a single-input OOM fails its job. `oom=recover` (P):

- Batch OOM (n > 1): requeue all tasks; the cap becomes n / 2 and grows back by one per batch that succeeds at the cap, never again to n or more (the ceiling). The model's activation scale becomes at least 1.1 × free memory / estimate of the failed batch, so memory-aware batching would not choose that batch again: a decoder's activations grow with its outputs, which the profile does not see (formula batches of 4 failed on a 4 GiB worker that the profile said holds 7).
- Single-input OOM: record the free memory as that input's floor (grown ×1.25 on repeat, capped below an empty worker's room) and requeue it.
- An OOM with all the room the worker can give (an empty worker's room) may be transient, since the worker frees its allocator cache after an OOM: the input is retried once more; a second such OOM fails its job, with the reason in the event log. The run continues.
- All pages of a job are registered before any of its tasks are queued, so failing a job mid-submit cannot orphan pages.

## 3.8. Output-length prediction **[new]** (C4)

- Target: the number of output tokens of a task of an autoregressive kind (formula, table with the default adapters).
- Features available before running: region width, height, aspect ratio, layout class and score, page source type; optionally cheap image statistics (ink density).
- Model: start with a quantile regressor (e.g. gradient-boosted trees) trained offline on OmniDocBench regions with tokens from real runs; update online per run is optional.
- Use 1 – batching: group tasks whose predicted lengths are close, so one long formula does not hold seven short ones.
- Use 2 – cost: feed predicted `max_out` into the run-time estimate for ordering, admission and long-batch detection.
- Evaluate: prediction error; batch-time spread; formula p95 batch time; on-time rate vs. the same system without prediction.
- Implementation:
  - Features: log width, log height and `log1p` of each hint. Hints are cheap facts computed in the worker after layout: `Workflow.annotate` adds them to regions (`Region.hints`), and the workflow copies them to the child task (`Task.hints`). For PP-StructureV3 formulas, the hints are connected ink components (≥ 3 px, Otsu threshold) and the inked share.
  - Model (`OutputModel` in the profile, key `output`): log-linear least squares. It is simpler than trees and was enough in an offline check on OmniDocBench formulas (2066 regions, LaTeX length as the target): held-out rank correlation 0.90 with ink components, 0.79 with area alone.
  - Data: every `batch_done` of an autoregressive model lists its inputs as `[width, height, hints, output_tokens]`. `schedocr fit-length RUN... --model M [--write]` fits the model and stores it in the profile.
  - Use 1 (`batch=length`, baseline `P+length`): `MemoryAwareBatch` picks mates by closest log predicted length instead of closest resized area. Same offline check, with P's window of 32 and batches of 8 (sum of the longest output per batch, lower is better): FIFO 57068, area 43753, predicted length 37442, oracle 31381.
  - Use 2 (cost) is not wired yet.

## 3.9. Admission control **[new]** (C5)

- On arrival, estimate the job's finish time from queued GPU work ahead of its deadline (cost model + predicted outputs) and the node's measured throughput.
- If it cannot finish on time and the node is overloaded, reject it immediately (fast failure) rather than accept it and make other jobs late. Variants to compare: no admission; reject when predicted late; reject only when the queue exceeds a GPU-time horizon.
- Rejected jobs count against the on-time rate in every report; the gain must appear as goodput, not as a smaller denominator.
- Implementation (`planner/admission.py`, switch `admission={off,late,horizon}`): work is estimated from the measured GPU time per finished page (moving average; a task's share of its batch's time); before a page has finished, every job is admitted. `late` predicts finish = now + (pages left of admitted jobs due no later + the job's pages) × page time / live workers and rejects when that is after the deadline and there is work ahead (a job late on an idle node is admitted). `horizon` rejects while queued GPU time per worker exceeds 120 s. `submit` returns whether the job was admitted; a rejection is a `job_rejected` event with the reason and the predicted finish. Output-length prediction (§3.8) will refine the page time.

## 3.10. Placement on several workers (C3)

With `N ≥ 2` workers on one GPU, each worker gets budget `B/N` and a set of kinds.

- Demand per kind = (ready tasks + tasks expected from unfinished parents × fan-out) × GPU time per task (moving average of finished batches).
- Kinds are assigned heaviest first to the least-loaded worker (LPT); a kind heavier than a fair share runs on several workers (one per fair share).
- **Long-batch isolation:** a long-batch kind (average batch > 0.6 s; before its first batch, any kind whose adapter declares `autoregressive`) never shares a worker with a head kind (declared by the workflow: `Workflow.head_kinds`, layout and text detection for PP-StructureV3). A long-batch kind goes first to workers that already run long batches and never takes the last worker free of them. This is what decides deadlines: otherwise every page's first stages wait behind multi-second batches.
- **Start-up:** all workers run all kinds until every kind has been measured, unless a long-batch kind has work, which triggers placement at once.
- **Stability:** at most one kind changes per 5 s, only if the busiest worker's demand drops by ≥ 20%; a redundant copy is removed if the busiest worker stays within 10%; a kind that changed is left alone for 30 s.
- Every change is a `placement` event (the initial placement too). A worker evicts the models of kinds it no longer runs before anything else.
- Implementation: `planner/placement.py` (`shared`, `fixed`, `auto` behind the `placement` switch); the planner builds a `PlacementView` each step (current kinds, head / long-batch / measured kinds, demand, which models fit which worker) from `planner/stats.py` (moving averages of batch and per-task time, fan-out per kind pair). `fixed` puts the kinds whose adapters are autoregressive (formula, table) on the first worker and the rest on the others.

## 3.11. Worker

- One process, one CUDA context, one runtime (§3.12), one VRAM budget enforced by that runtime.
- Executes one command at a time; reports wall time, compute time, input-transfer time, output lengths, and two memory figures: the device reading after the batch (device-wide on WSL2) and the allocator's high-water mark during it (exact, per process).
- **Start-up**: the worker configures its runtime (which also creates the CUDA context) and warms up by loading and unloading one model, then answers the node's first `Ping`; the node starts the run clock only when every worker is ready. The first model of a process otherwise pays ~10 s of one-off costs (importing the model library, GPU library handles, kernel selection) that belong to no later load; every system compared starts warm. A worker that dies while starting is reported at once.
- Page images arrive once per page (`put_page`) and stay cached until the page is released (`drop_page`); each task's input is cut from its page by the workflow (`input_image`: the page itself, a box crop, or a perspective crop for a text line).
- The worker logic (`worker/worker.py`) is transport-free: it maps a command to a result and is unit-tested with a fake runtime; the process loop around it (`worker/process.py`) only moves messages.
- **Protocol** (`worker/protocol.py`): strict request/reply over ZeroMQ (REQ on the node, REP in the worker). One message type, `Request(command, put, drop)`: the images of pages the worker does not hold yet travel with the first `Run` that needs them; pages to release ride on the next request. Encoding is pickle protocol 5 (numpy arrays without per-element conversion); both ends are this package's processes on one machine and the socket listens on loopback only.
- **Failure**: an error other than `OutOfMemory` makes the worker reply `WorkerDied(reason)` and exit; a worker that exits without replying (killed, crash) is detected by the pool from its process state. The node restarts the worker (at most 3 times per worker, `MAX_RESTARTS`; the restart blocks the loop while the new process warms up) and the planner gives it back its kinds; meanwhile the kinds of a dead worker go to the live worker with the fewest kinds, so every kind keeps a worker. The batch it was running is requeued once and its tasks then run alone, so an input that kills workers is isolated: if it kills one again, its job fails and nothing else does. With no live worker left the run stops with an error. Children of a node (workers, assembly) exit by themselves when the node is gone (`lifecycle.exit_with_parent`). Stall detection: with work pending and nothing sent, received or assembled for 300 s (30 min while a worker runs a command, since one batch may take minutes), the node logs a `stalled` event with the planner's state and stops with an error. A worker whose replacement cannot start is stopped and left out.
- The runtime translates its out-of-memory error into the standard `OutOfMemory`; any other CUDA error is fatal for the process (the node restarts it).

## 3.12. Models, runtimes and workflows

Goal: a new model, runtime, task kind or pipeline is added as new files plus config, without changing the planner, the node loop or existing adapters. The interfaces below are fixed first; only the implementations needed now are written (Paddle runtime, PP-StructureV3 adapters and workflow).

**Task contracts.** Each task kind has a typed input and output, independent of any model:

| Kind | Input | Output |
|---|---|---|
| `layout` | page image | regions: box, class, score, reading order |
| `text_det` | page image (or region) | text-line polygons |
| `text_rec` | line crop | text, confidence, output tokens |
| `table` | table crop | structure (HTML tokens) and cell polygons, output tokens |
| `formula` | formula crop | LaTeX, output tokens |

Every output also carries what the planner learns from: `output_tokens`, the decoding steps an autoregressive model spent (LaTeX characters for a formula, structure tokens for a table; 0 for other kinds). Images are BGR arrays, as OpenCV decodes them.

**Model adapter** (strategy, one per model):

```python
class ModelAdapter(Protocol):          # built as factory(options) from the catalog entry
    kind: TaskKind
    runtime: str                       # the runtime it needs
    @property
    def spec(self) -> AdapterSpec      # max_batch, input resize rule, autoregressive; known after load
    def load(self, runtime: Runtime) -> None   # includes a warm-up run
    def unload(self) -> None
    def run(self, inputs: Sequence[TaskInput]) -> list[TaskOutput]   # raises OutOfMemory
```

- The planner sees only the model's profile; it never sees the adapter. The profiling tool copies the adapter's `spec` into the profile, so the planner gets the spec from there.
- `spec.autoregressive` replaces any guess from profile coefficients for long-batch detection (§3.10) and marks the kinds that get output-length prediction (§3.8).

**Runtime** (one per worker process):

```python
class Runtime(Protocol):               # built as factory(device_index=..., model_dir=...)
    name: str                          # "paddle", later e.g. "onnxruntime", "torch"
    @property
    def device(self) -> str            # e.g. "gpu:0"
    def configure(self, budget: BudgetSplit | None) -> None   # enforce the budget, init the engine
    def memory_stats(self) -> MemoryStats   # used / peak / limit
    def reset_peak(self) -> None
    def release(self) -> None          # return cached memory to the device
```

`BudgetSplit` = budget, of which the part outside the allocator; the runtime limits its allocator to the rest. The part outside is the profile's idle context plus `RUN_GROWTH_BYTES` (64 MiB) for what grows outside the allocator while a worker runs (D-14); the planner accounts for the same amount per worker, and the PaddleX baseline gets the same split. Paddle's own counters miss predictor memory, so the Paddle runtime reads device memory from NVML relative to its start (on WSL2 that is a worker's footprint only while it is the sole GPU process; the allocator limit is what enforces the budget).

- Paddle: allocator limit (`FLAGS_gpu_memory_limit_mb`, retry time 1 ms). Other runtimes bring their own limit (e.g. ONNX Runtime `gpu_mem_limit`, PyTorch per-process memory fraction) and, if their dependencies conflict, their own venv; a worker runs one runtime, so they never share a process.

**Workflow** (strategy for the page DAG):

```python
class Workflow(Protocol):
    name: str
    kinds: frozenset[TaskKind]
    def start(self, job: Job, page: Page, new_id: NewTaskId) -> list[Task]                 # root tasks
    def children(self, task: Task, output: TaskOutput, new_id: NewTaskId) -> list[Task]    # regions → crops
    def input_image(self, task: Task, page: Image) -> Image                                # in the worker
    def assembler(self) -> Assembler                                                       # in assembly processes

class Assembler(Protocol):
    def assemble(self, page: PageOutputs, image: Image, *, final: bool = False) -> PageDocument | NeedsTasks
```

The planner calls the workflow to expand tasks and never encodes the pipeline itself; task expansion is pure, `input_image` runs in the worker (OpenCV), `assembler()` in the assembly processes. One implementation at first: PP-StructureV3.

**Assembly.** When every task of a page has finished the page is *ready*; the node has it assembled in a CPU process (`node/assembly.py`) and the result is either a `PageDocument` (Markdown and blocks in reading order) or `NeedsTasks(requests)`: tasks assembly needs that nobody scheduled. A `TaskRequest` is a kind, a box on the page and attributes, without an id; the planner turns it into a task of the page (`extend_page`), and once those finish the page is ready again with all outputs. The node allows 3 attempts; the last is `final` and must finish with what it has. The page is done (`page_done`, then `job_done`) only when assembled (`complete_page`); an assembly error fails the job.

PP-StructureV3's assembler (`workflow/ppstructure/assemble.py`) reuses PaddleX 3.7.2's own layout-parsing code (reading order, block grouping, title levels, table cell filling, Markdown), importing only its pure-Python part (no Paddle; ~5 s to import, once per assembly process). PaddleX calls a text recognizer during assembly (a line straddling two blocks is read again per block; a block with no detected line is read whole): here the recognizer answers from the page's `assembly` recognition tasks and returns the crops it cannot answer as requests. Inputs follow `PPStructureV3.predict` exactly: text detection runs after layout on the page with formula regions painted white, and text lines, tables and assembly's extra recognitions are cut from that page (formula boxes travel with the tasks as the `mask` attribute and are painted in the worker, on the crop only); embedded images are gathered from the original page. Region boxes are truncated to integers as PaddleX crops them: a one-pixel shift of a table crop can change its structure. The import-rule test lets only `assemble.py` modules import PaddleX, and never Paddle.

**Registry and config.** Adapters, runtimes and workflows register under a name; `configs/models.yaml` maps each kind to an adapter name, a runtime and options. Discovery is a plain registry: `plugins.load_builtin()` imports the built-in plugin modules once per entry point (importing them loads no framework; adapters import theirs on `load`). Loading plugins from installed packages (entry points) can be added there alone.

**Admission of a new model.** A model can be used only when:

1. its adapter passes the **contract checks** (`models/contract.py`, run by `tests/contract/`): outputs match the kind's contract; an over-budget batch raises `OutOfMemory` and the model still works afterwards; a second load/unload cycle leaves no more memory behind than the first (the first load also creates the process's CUDA context and handles, ~190 MiB); peak memory stays within the configured budget;
2. a **profile** exists for it on the target GPU, produced by the profiling tool (the same tool for every adapter). Without a profile the planner refuses the model rather than guess its costs.

| To add | New files | Existing code changed |
|---|---|---|
| Another model for a kind | adapter + config line + profile | none |
| Another runtime | runtime + its budget check | none |
| Another task kind | contract + adapter + workflow step | the kind list only |
| Another pipeline | workflow | none |
| Plugins from installed packages | — | the registry's discovery function |

## 3.13. Events

| Event | Fields |
|---|---|
| `job_arrived` | job, pages, deadline |
| `job_admitted` / `job_rejected` | job, reason, predicted finish |
| `load` / `evict` | worker, model, bytes, time |
| `batch_start` / `batch_done` | worker, model, size, free bytes (start); timing, peak bytes, reserved peak bytes, max output (done) |
| `oom` | worker, model, size, free bytes, inputs |
| `placement` | kinds per worker |
| `assembly` | page, attempt, assembly time, tasks requested |
| `page_done` | page, job, latency |
| `job_done` / `job_failed` | job, latency, on time, reason |

## 3.14. Configuration

- `configs/models.yaml`: per kind, the adapter, runtime and options (precision included).
- `configs/profiles/*.yaml`: cost-model coefficients per GPU, with the calibration run that produced them.
- Run options (budget, workers, policy switches, trace) on the CLI; every run writes its full resolved config next to its event log.
- Policy switches instead of separate policies: `order={fifo,edf}`, `batch={fixed,memory}`, `residency={all,lru,lookahead}`, `oom={basic,recover}`, `admission={off,late,horizon}`, `placement={shared,fixed,auto}`, with `batch=length` for length-aware batching. Baselines are named combinations (`BASELINES`: B0, B1, P, P+admission, P+length; §4.3 of 04-experiments); `replay --set switch=value` overrides one switch.

## 3.15. Dispatcher (phase 2, C6)

- Sans-I/O like the planner (`dispatch/`): reports and job ends in, routes out; it imports only `core`.
- **Node report** (`core/report.py`, `Planner.report`): per worker its kinds, resident models and free budget; admitted unfinished jobs with deadline and pages left; measured GPU time per page; queued GPU time (with learned fan-out); `cold_ns`, the load time of head-kind models that no worker holds.
- **Routing** (`dispatch/routing.py`, `ROUTERS`): `rr` round-robin; `ll` fewest pages left; `state` earliest predicted finish = `cold_ns` + (pages due no later than the job + the job's pages) × the node's page time / its live workers. A node with no measured page time is assumed as fast as the others; with nothing measured, `state` is `ll`. Each node is seen as its last report plus the jobs routed to it since that the report does not show, so a burst does not all go to one node.
- **Dispatcher** (`dispatch/dispatcher.py`): jobs are held until a node has reported. A node silent for 3 s is down (`node_down`). Its jobs that have not ended are routed again, earliest deadline first: a page is idempotent, so the first end of a job counts. A node that reports again is up (`node_up`). What a node reports holding is the truth about where a job is: a reported job is never routed again, so a node back from down keeps its jobs rather than getting them twice. Events: `job_arrived`, `job_routed`, `node_up`, `node_down`.
- **Transport** (`cluster/`): the dispatcher binds a ZeroMQ ROUTER socket; each node connects a DEALER whose identity is its name. Messages: `Assign(job, remaining_ns, page sources)`, `Ack(job)` and `Stop` to nodes; `Report` (every second) and `Ended(job, how, ago_ns)` back. A deadline travels as the time remaining, since clocks differ by node; the node keeps it even when already past (so EDF orders a re-routed late job as its first node did) and moves the arrival with it. A node ignores an `Assign` of a job it holds. `Ended` is sent again with every report until the dispatcher acknowledges it, and the dispatcher acknowledges only once the end is in its log, so endings survive a dispatcher restart; `ago_ns` lets the dispatcher time the end on its own clock. A node never blocks on the link: while the dispatcher is down, at most 50 messages wait and later ones are dropped (reports come every second, endings again until acknowledged). Deadlines in a report are on the node's clock; the dispatcher moves them to its own by the report's timestamp.
- **Node side:** the node loop serves an `Intake` (`node/intake.py`): `TraceIntake` for single-node replay, `DispatcherLink` for phase 2. The loop gives the intake a way to build a report and tells it how each job ended; nothing else in the node changes.
- **Dispatcher process** (`bench/dispatch.py`, `schedocr dispatch`): waits until every node has reported (each warms its models first), then replays the trace on its own clock, routes, and records `job_done` (with latency and on-time), `job_failed` and `job_rejected` when a node reports the end. So its event log gives the end-to-end metrics, routing and re-routing included; page metrics stay in the nodes' logs. With every node down for 60 s, the remaining jobs fail and the run stops. `--resume` replaces a dispatcher that died: same `--out`, the same trace clock (its start is in `config.json`), the jobs its log shows ended are skipped, arrivals already logged are not logged again, and for at least two report periods it only listens, so the nodes' reports say which jobs they hold and their resent endings arrive; the rest are routed again.
- Not done yet: HTTP intake for clients.

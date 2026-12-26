# 3. Design

## 3.1. Planner interface (sans-I/O)

```python
class Planner:
    def __init__(self, workflow, profiles, use, workers: Sequence[WorkerSpec], policies: Policies)
    def submit(self, job: Job, now_ns: int) -> None
    def on_result(self, result: Result, now_ns: int) -> None
    def step(self, now_ns: int) -> list[Command]                # one command per idle worker
    def take_ready(self) -> list[PageOutputs]                   # pages whose tasks are all done
    def extend_page(self, page_id, requests: Sequence[TaskRequest]) -> None   # assembly needs more
    def complete_page(self, page_id, now_ns) -> None             # assembled: the page is done
    def fail_job(self, job_id, reason, now_ns) -> None
    def worker_restarted(self, worker_id, now_ns) -> None       # it takes back its kinds
    def command_dropped(self, worker_id) -> None                 # not sent: its jobs failed
    def take_events(self) -> list[Event]                        # for the event log
    idle, running, can_progress                                 # properties for the node loop
    def queued(self) -> dict[TaskKind, int]                     # tasks waiting, per kind
    def describe(self) -> dict                                  # state dump (stall detection)
```

- Inputs are events with explicit timestamps; the planner never reads a clock, so tests drive it with a fake clock.
- Policies are strategies composed per run (`planner/policies.py`): `Ordering.key(task, job, page)` / `choose(heads, switch_ns)`, `Batching.window(model, cap)` / `select(model, candidates, room, oom)`, `Residency.preload(worker, models)` / `victim(worker, keep, next_use)`, `OomHandling` (caps, input floors, activation scale) and `Placement.initial(view)` (§3.10). A switch value names one implementation; baselines name a combination (`B0` = fifo + fixed + all + basic, `B1` = fifo + fixed + lru + basic, `P` = edf + memory + lookahead + recover; all with `placement=shared`). New policies are new classes in the tables, not branches in the planner.
- `step` lets the ordering choose, for each idle worker, among the kinds with work that it may run; if the model is not resident it loads it (or evicts the residency policy's victim first). Batching then selects the batch from a window at the front of the kind's queue; if the head alone is not expected to fit the free memory, the residency policy's victim is evicted first, and with nothing left to evict the head runs alone anyway (OOM handling decides what a failure means). If the model can never fit (nothing may be evicted), the head's job fails with the reason instead of the planner stalling.
- Commands: `Load(worker, model)`, `Evict(worker, model)`, `Run(worker, model, tasks)`. A worker runs one command at a time.
- Results: `Loaded(weights_bytes, timing)`, `Evicted(timing)`, `RunDone(outputs, timing, peak_bytes, reserved_peak_bytes)`, `RunOom(tasks)`, `LoadOom`, `WorkerDied(reason, sent)`. `RunOom` carries no memory figure: the planner knows what it expected to be free from its own accounting.
- Children of a finished task (regions from layout, lines from det) are created through the workflow (§3.12); the planner tracks the page DAG without encoding the pipeline. A region or line with nothing inside the page (or a text line under a pixel high or wide) gets no task: its crop would be empty.

## 3.2. State

- Per job: pages, deadline, pages left. Per page: tasks outstanding, results gathered so far. Per kind: ready queue. These are kept by the job book (`planner/jobs.py`), which also emits the job and page events.
- Per worker: budget, overhead outside the allocator (`WorkerSpec.overhead_bytes`: the profiled CUDA context + 64 MiB of growth, the same figure the worker's allocator limit leaves out), resident models, running command, kinds it may run (placement). Resident memory is counted with the **profiled** weights: the weights a worker reports right after a load are logged only, since device readings lag on WSL2.
- Learned: which kinds create which; after OOMs, per-input memory floors, per-model batch caps, ceilings and activation scales, and per-worker load floors.

## 3.3. Cost model

Per model, linear in the batch:

- weights: `weights_bytes`; load time `load_ns`, evict time `evict_ns`;
- activations: `act_base + act_per_item × n + act_per_px × padded_px`;
- run time: `run_base + run_per_item × n + run_per_px × padded_px + run_per_out × max_out`.

`padded_px` follows the resize rule the adapter declares (text detection: longest side capped at its limit; text lines to height 48, padded to the widest line in the batch). Layout, table and formula declare none, so their `padded_px` is the crops' raw area, although the models resize every input to one size (800×800, 488×488 and 768×768): there it stands for what the input holds, not for the tensor (for formula, longer crops decode longer outputs), the profile is fitted on it, and padding waste plays no part in choosing their mates (layout and table fitted no per-pixel activation term). `max_out` is the longest output in the batch (tokens), which dominates autoregressive models. Coefficients come from a profiling run. The planner reads the weights, the activation terms and the load time (the switch cost of the ordering); run and evict times are measured and kept in the profile for reporting, and no decision reads them since admission control was removed (D-21). Profiles are versioned YAML files; a bench run keeps a copy of the one it used.

**Profiling tool** (`schedocr profile`, `profiling/`). One worker on a fresh runtime, on the worker's own code path:

1. *Inputs*: real pages in a random order (fixed seed), taken 10 at a time until at least 30 are read and every kind has at least 24 inputs (tables are rare); the root models run on them and the workflow's children give the crops and lines each later kind receives in production.
2. *Load cost*: load/evict cycles; weights = settled device memory after the load minus before.
3. *Run cost*: about 18 batches spread over the batch sizes up to the adapter's `max_batch`, each of similar-size inputs, taken across the size range; each shape once to warm up, then repeated. Time is the worker's compute time; activation = settled device memory right after the run minus before it (the allocator keeps what the run reserved until released, so no sampling during the run is needed). Batches that hit OOM are recorded and left out of the fit.
4. *Fit*: non-negative least squares on relative error (weights 1/cost: costs span orders of magnitude, and plain squared error lets the largest batch decide the fit) over `base, per_item, per_px` (+ `per_out` when `spec.autoregressive`), exhaustive over term subsets; reported with the median relative error (R² misleads when a cost barely varies, e.g. detection on pages resized to one size). The profile's `max_batch` is the largest size that still raises throughput by ≥ 5 % *according to the fitted cost* for a typical input: raw samples differ in inputs, and a batch's longest output grows with its size, which would hide the gain of batching a decoder.
5. *Context*: device memory the worker holds with no model loaded after it has run models (CUDA context, kernels). `schedocr profile --context-only` measures only this again and updates it in an existing profile.

The raw samples are written next to the profile (`<profile>.samples.jsonl`), so a profile can be inspected without the GPU.

Memory comes from NVML (Paddle's counters miss predictor memory); readings settle 0.5 s because NVML lags on WSL2. Profiling runs under a 12 GiB budget (the allocator limit is that minus a generous 300 MiB context estimate), so an oversized batch fails with OOM instead of spilling to system memory. `--kind` measures only some kinds again and replaces theirs in an existing profile, keeping its context (measured after every model ran).

## 3.4. Ordering: EDF

- Deadline per job = arrival + 10 s + 5 s × pages (`core/jobs.py` `Slo`, applied by whoever accepts the job; the planner only reads `Job.deadline_ns`).
- Among ready tasks of a kind, the planner takes them in order of their job's deadline (ties: arrival).
- The kind to run next on an idle worker is the one holding the task with the earliest deadline among the kinds that worker may run, preferring a resident model when deadlines are close: a resident kind whose head deadline is within the load time of the earliest head's model wins. So `order=edf` is two mechanisms, deadline order and this preference for a resident model; `order=fifo` takes the earliest arrival whatever its load costs, and jobs that arrive at the same instant interleave page by page. Removing EDF (E2) removes both.
- The preference bounds how far apart the two deadlines are, not how much work goes first. Two consequences, both known limits:
  - *A job's own pages.* They share one deadline, so while a model still has to load, the resident one first runs over every page of the job: layout over the whole document, then the next model. That saves loads, but all page images of the job are in memory at once, in the node and in the worker, and its first page is done later than page by page. The server therefore limits a job to 1000 megapixels (`MAX_JOB_PIXELS`, about 500 A4 pages): 3 GB of host memory in the node and as much in each worker. This is a limit per job, not on the server's memory: long jobs that arrive within seconds of one another have close deadlines and may all be open together. `parse` has no limit; it reads the user's own files.
  - *A more urgent job.* If its next model must load and a long job is due within that load time, the long job's work on the resident model goes first, all of it, so the urgent job may wait much longer than the load it was meant to save, and be late for it.
  Bounding the work that may go first (pages open at a time, or run time ahead of the urgent head) would remove both; it changes the planner that E1–E3 measured, so it is left as the next step (05-plan §5.5).
- Why not group all pages of a kind across jobs: it saves model switches but makes short jobs wait behind long ones.

## 3.5. Batching: memory-aware

- The head of the queue always leads the batch. Mates come from a window of 4 × min(`max_batch`, OOM cap) tasks at the front of the queue, closest `padded_px` first (padding waste is real memory and time where the adapter declares a resize rule; for the kinds that declare none, the closest raw area), added while the activation estimate × the model's learned scale fits the worker's free budget (budget − overhead − resident weights; the overhead is the context plus `RUN_GROWTH_BYTES`), up to `max_batch` and the OOM cap.
- An input with a floor (§3.7) runs alone, and only with more free memory than its floor; with fixed batches too (only under `oom=recover`, the E2 cell without memory-aware batching): it is never a mate, and a head with one takes no mates.

## 3.6. Residency

- Load on demand when the chosen kind is not resident.
- If the budget is short, evict the resident model needed furthest in the future (Belady-like lookahead), never one with a running batch. A model's next use is its kind's queue head; with an empty queue, the earliest queued or running task of a kind seen to create its kind (edges between kinds are learned from finished tasks); with neither, no known need, and such models go first. Ties go to the larger model. Only one level of creation is looked at: text recognition, two levels below layout, has no known need while pages wait for layout, so it is evicted early (a known limit).

## 3.7. OOM recovery

`oom=basic` (B0, B1): a batch OOM requeues the batch and halves the model's batch cap for the rest of the run (it never rises: with several workers, a large batch sent earlier can fail after a smaller one); a single-input OOM fails its job. `oom=recover` (P):

- Batch OOM (n > 1): requeue all tasks; the cap becomes n / 2 (never higher than it was, nor than the ceiling) and grows back by one per batch that succeeds at the cap, never again to n or more (the ceiling) if the batch failed with all the room the worker can give the model; with less (other models held the rest), there is no ceiling, since the batch may fit once they leave. The model's activation scale becomes at least 1.1 × free memory / estimate of the failed batch, so memory-aware batching would not choose that batch again, but one failure at most doubles it (`SCALE_STEP`; a small batch failing with much room, perhaps transiently, would otherwise make every later batch look huge, and repeated failures still get there): a decoder's activations grow with its outputs, which the profile does not see (formula batches of 4 failed on a 4 GiB worker that the profile said holds 7). The scale never comes down: a transient OOM also raises it, which can only make later batches of that model smaller (a known limit; memory-aware batching admits a batch whose estimate just fits, with no margin, so early OOMs near the limit are expected).
- Single-input OOM: record the free memory as that input's floor (one per input, whichever worker ran it: the workers of a node share one budget and overhead, and the planner refuses workers that do not) (grown ×1.25 on repeat, capped below the most room the worker can give it) and requeue it. Whatever the batching, the planner does not run an input again until it has more free memory than its floor: it evicts first, and runs it anyway only when nothing can be evicted.
- An OOM with all the room the worker can give (with every other model evicted, or, under residency `all`, what is free) may be transient, since the worker frees its allocator cache after an OOM: the input is retried once more; a second such OOM fails its job, with the reason in the event log. The run continues. An input that runs out of memory alone 8 times (`MAX_INPUT_OOMS`) fails its job in any case, so no input can hold a worker forever.
- Load OOM (the weights, or the warm-up input run right after them; any `oom` policy): the adapter lets go of what it loaded and the worker replies `LoadOom`. Below the most room the worker can ever give a load (everything evicted; with residency `all`, which never evicts, what is free now), the planner records the free memory as the model's load floor on that worker and loads it there again only with more free memory. At that most room the OOM may be transient and the load is tried once more (again if that most room grows later, but not at a smaller one); a second such OOM means the model cannot load on that worker. Its work then waits for another live worker of the kind that can still load it; with none, it fails like work whose model does not fit. A successful load or a restart forgets the worker's floor for the model. Logged as an `oom` event of size 0. Whether a model fits counts its profiled weights only, not the warm-up input run after them (a known limit; no run so far had a load OOM).
- All pages of a job are registered before any of its tasks are queued, so failing a job mid-submit cannot orphan pages.

## 3.8. Output-length prediction (removed)

Dropped with its experiment (D-15). Batch run time still grows with the longest output (`run.per_out_ns`, fitted from measured `max_out`); the planner does not predict it.

## 3.9. Admission control (removed)

Rejecting jobs predicted late on arrival was built and measured under overload, then dropped with its experiment (D-21). Every job that arrives is accepted.

## 3.10. Placement on several workers (C3)

With `N ≥ 2` workers on one GPU, each worker gets its own budget (`--budget-gib` is per worker; `2×4` is two workers of 4 GiB) and a set of kinds, decided at start (the `placement` switch):

- Every budget must hold each model alone (the planner refuses to start otherwise), so every worker can run every kind.
- `shared`: every worker runs every kind. Each worker loads its own copy of the models it uses.
- `fixed`: the kinds whose adapters declare `autoregressive` (formula, table) on the first worker (unless every page runs it first, which no autoregressive kind of PP-StructureV3 is), everything else on the others, so layout and text detection never wait behind long decoder batches.
- When a worker dies, each kind only it ran goes to the live worker with the fewest kinds; a restarted worker takes its kinds back. Every change is a `placement` event (the initial placement too); a worker evicts the models of kinds it no longer runs before anything else.
- No placement from measured load: an automatic placement was built and tried in E3 and did not beat `shared`; it was removed (D-19).
- Implementation: `planner/placement.py` (the policies), `planner/coverage.py` (changes over a run: covering a dead worker, giving back on restart).

## 3.11. Worker

- One process, one CUDA context, one runtime (§3.12), one VRAM budget enforced by that runtime.
- Executes one command at a time; reports wall time, compute time, input time (cutting the crops out of the page images, which arrived with an earlier request), output lengths, and two memory figures: the device reading after the batch (device-wide on WSL2) and the allocator's high-water mark during it (exact and per process for what the allocator holds; memory outside the allocator, such as predictor and library workspaces, is not in it).
- **Start-up**: the worker configures its runtime (which also creates the CUDA context) and warms up by loading and unloading one model, then answers the node's first `Ping`; the node starts the run clock only when every worker is ready. The first model of a process otherwise pays ~10 s of one-off costs (importing the model library, GPU library handles, kernel selection) that belong to no later load; every system compared starts warm. A worker that dies while starting is reported at once.
- Page images arrive once per page (`put_page`) and stay cached until the page is released (`drop_page`); each task's input is cut from its page by the workflow (`input_image`: the page itself, a box crop, or a perspective crop for a text line). A text line's task size is that of its recognizer input: the perspective crop's edge lengths, turned by 90° when its height is at least 1.5 × its width, not its bounding box (`workflow/ppstructure/geometry.py`, shared by the planner's task sizes and the worker's crop, measured in float32 as PaddleOCR does).
- The worker logic (`worker/worker.py`) is transport-free: it maps a command to a result and is unit-tested with a fake runtime; the process loop around it (`worker/process.py`) only moves messages.
- **Protocol** (`worker/protocol.py`): strict request/reply over ZeroMQ (REQ on the node, REP in the worker). A `Request(command, put, drop)` carries each command, answered by its result; `Ping`/`Ready` checks that a started worker is up and `Stop`/`Stopped` ends it. The images of pages the worker does not hold yet travel with the first `Run` that needs them; pages to release ride on the next request, so a worker that goes idle keeps the images of its last pages in host memory until its next command. Encoding is pickle protocol 5 (numpy arrays without per-element conversion); both ends are this package's processes on one machine, and the socket is an `ipc://` file in a directory only the node's user can enter (a reply is unpickled, so no other local user may connect).
- **Failure**: an error other than `OutOfMemory` makes the worker reply `WorkerDied(reason)` and exit (`sent=False` when the pool found the process gone as it sent a command: nothing of it ran, so its tasks are requeued without becoming suspects); a worker that exits without replying (killed, crash), busy or idle, is detected by the pool from its process state, and a request to a worker whose process is gone is never waited on (it is sent without blocking). The node restarts the worker (at most 3 times per worker in any hour, `MAX_RESTARTS`; past that it stays down) without waiting for it: the pool watches the new process while the loop goes on, and once it answers a ping the planner gives it back its kinds; meanwhile the kinds of a dead worker go to the live worker with the fewest kinds, so every kind keeps a worker. The batch it was running is requeued once and its tasks then run alone, so an input that kills workers is isolated: if it kills one again, its job fails and nothing else does. With no live worker left (none starting either) the run stops with an error, also when idle, so a server never takes a job it cannot run. Children of a node (workers, assembly) exit by themselves when the node is gone and ignore SIGINT, so a Ctrl-C reaches only the node, which drains (`lifecycle.start_child`). A command or an assembly that hangs ends its own process (02-architecture §2.5), which is then handled as a crash. Closing never waits on an assembly process stuck in a page: it is terminated. A page image not decoded within 300 s fails its job; images decode on daemon threads, so a hung decode does not keep the server from exiting. Known limit: the loop itself waits on a page image it is about to send and on stopping a dead worker's process (up to about 15 s), and nothing else moves meanwhile. Stall detection: with work pending and nothing sent, received or assembled for 300 s (30 min while a worker runs a command, since one batch may take minutes), the node logs a `stalled` event with the planner's state and stops with an error. A replacement that fails to start (or does not within 300 s) is recorded as `worker_died` (reason "did not start: …") and restarted again within `MAX_RESTARTS`; while one warms up, the run does not stop for lack of a live worker, and stall detection allows it 30 min.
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

Every output also carries `output_tokens`, the decoding steps an autoregressive model spent (LaTeX characters for a formula, structure tokens for a table; 0 for other kinds), logged per batch as `max_out` and used by profiling. Images are BGR arrays, as OpenCV decodes them.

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
- `spec.autoregressive` marks the kinds the fixed placement puts on their own worker (§3.10) and those whose cost model has an output-length term.

**Runtime** (one per worker process):

```python
class Runtime(Protocol):               # built as factory(device_index=..., model_dir=...)
    name: str                          # "paddle", later e.g. "onnxruntime", "torch"
    @property
    def device(self) -> str            # e.g. "gpu:0"
    def configure(self, budget: BudgetSplit | None) -> None   # enforce the budget, init the engine
    def memory_stats(self) -> MemoryStats   # used / peak / reserved peak (high-water) / limit
    def reset_peak(self) -> None
    def release(self) -> None          # return cached memory to the device
```

`BudgetSplit` = budget, of which the part outside the allocator; the runtime limits its allocator to the rest. The part outside is the profile's idle context plus `RUN_GROWTH_BYTES` (64 MiB) for what grows outside the allocator while a worker runs (D-14); the planner accounts for the same amount per worker. Paddle's own counters miss predictor memory, so the Paddle runtime reads device memory from NVML relative to its start (on WSL2 that is a worker's footprint only while it is the sole GPU process; the allocator limit is what enforces the budget).

- Paddle: allocator limit (`FLAGS_gpu_memory_limit_mb`, retry time 1 ms). Other runtimes bring their own limit (e.g. ONNX Runtime `gpu_mem_limit`, PyTorch per-process memory fraction) and, if their dependencies conflict, their own venv; a worker runs one runtime, so they never share a process.

**Workflow** (strategy for the page DAG):

```python
class Workflow(Protocol):
    name: str
    kinds: frozenset[TaskKind]
    head_kinds: frozenset[TaskKind]                         # every page runs these first
    def start(self, job: Job, page: Page, new_id: NewTaskId) -> list[Task]                 # root tasks
    def children(self, task: Task, output: TaskOutput, new_id: NewTaskId) -> list[Task]    # regions → crops
    def input_image(self, task: Task, page: Image) -> Image                                # in the worker
    def assembler(self) -> Assembler                                                       # in assembly processes

class Assembler(Protocol):
    def assemble(self, page: PageOutputs, image: Image, *, final: bool = False) -> PageDocument | NeedsTasks
```

The planner calls the workflow to expand tasks and never encodes the pipeline itself; task expansion is pure, `input_image` runs in the worker (OpenCV), `assembler()` in the assembly processes. One implementation at first: PP-StructureV3.

**Assembly.** When every task of a page has finished the page is *ready*; the node has it assembled in a CPU process (`node/assembly.py`) and the result is either a `PageDocument` (Markdown, blocks in reading order, and the figures the Markdown links to, as JPEG) or `NeedsTasks(requests)`: tasks assembly needs that nobody scheduled. A `TaskRequest` is a kind, a box on the page and attributes, without an id; the planner turns it into a task of the page (`extend_page`), and once those finish the page is ready again with all outputs. The node allows 3 attempts; the last is `final` and must finish with what it has. The page is done (`page_done`, then `job_done`) only when assembled (`complete_page`); an assembly error fails the job. When an assembly process dies, every page queued in its pool fails with it and is assembled once more alone, one at a time, while other ready pages wait; a page that dies a second time fails its job, and one that comes through alone counts as cleared (02 §2.5).

PP-StructureV3's assembler (`workflow/ppstructure/assemble.py`) reuses PaddleX 3.7.2's own layout-parsing code (reading order, block grouping, title levels, table cell filling, Markdown), importing only its pure-Python part (no Paddle; ~5 s to import, once per assembly process). PaddleX calls a text recognizer during assembly (a line straddling two blocks is read again per block; a block with no detected line is read whole): here the recognizer answers from the page's `assembly` recognition tasks and returns the crops it cannot answer as requests. Inputs follow `PPStructureV3.predict` exactly: text detection runs after layout on the page with formula regions painted white, and text lines, tables and assembly's extra recognitions are cut from that page (formula boxes travel with the tasks as the `mask` attribute and are painted in the worker, on the crop only); embedded images are gathered from the original page. Those the Markdown links to go back with the page (`PageDocument.images`, JPEG); the server keeps them for its clients (`server/spool.py`) and `--out` writes them beside the Markdown, under `imgs/<page index>/`, since two pages may name a figure alike. Region boxes are truncated to integers as PaddleX crops them: a one-pixel shift of a table crop can change its structure. The import-rule test lets only `assemble.py` modules import PaddleX, and never Paddle; another checks that importing the assembler loads no `paddle` module.

**Registry and config.** Adapters, runtimes and workflows register under a name; `configs/models.yaml` maps each kind to an adapter name, a runtime and options. A node runs one runtime (`paddle`, or the hidden `--runtime` option), and refuses to start if a model in use names another. Discovery is a plain registry: `plugins.load_builtin()` imports the built-in plugin modules once per entry point (importing them loads no framework; adapters import theirs on `load`). Loading plugins from installed packages (entry points) can be added there alone.

**Accepting a new model.** A model can be used only when:

1. its adapter passes the **contract checks** (`models/contract.py`, run by `tests/contract/`): outputs match the kind's contract; an over-budget batch raises `OutOfMemory` and the model still works afterwards; a second load/unload cycle leaves no more memory behind than the first (the first load also creates the process's CUDA context and handles, ~190 MiB); the allocator's peak stays within its limit (the device reading would also count the context, which lies outside it);
2. a **profile** exists for it on the target GPU, produced by the profiling tool (the same tool for every adapter). Without a profile the planner refuses the model rather than guess its costs.

| To add | New files | Existing code changed |
|---|---|---|
| Another model for a kind | adapter + config line + profile | none |
| Another runtime | runtime | `check-budget` (`runtime/checks.py`), which knows only the Paddle runtime |
| Another task kind | contract + adapter + workflow step | the kind list only |
| Another pipeline | workflow | none |
| Plugins from installed packages | — | `plugins.load_builtin()` |

## 3.13. Events

| Event | Fields |
|---|---|
| `run_start` / `run_end` | (the run's clock starts and stops) |
| `job_arrived` | job, pages, arrival (when it was accepted), deadline |
| `load` / `evict` | worker, model, time (load also `weights_bytes`) |
| `batch_start` / `batch_done` | worker, model, size as planned (a run the node drops or trims because a job failed meanwhile has no `batch_done`, or a smaller one), free bytes `room_bytes` (start); wall, compute and input time, peak bytes, reserved peak bytes, max output (done) |
| `oom` | worker, model, size (0: a load), free bytes `room_bytes` |
| `placement` | kinds per worker |
| `assembly` | page, attempt, assembly time, tasks requested |
| `page_done` | page, job, latency |
| `job_done` / `job_failed` | job, latency, on time, reason |
| `worker_died` / `worker_restarted` | worker, reason (died) |
| `stalled` | the planner's state when nothing progressed (the run then stops) |
| `queues` | tasks waiting per kind; pages handed to assembly (being assembled or queued for a free process) and held back from it (one assembled alone after its process died); when they changed, at most once a second (`QUEUES_EVERY_NS`), and at the end of the run if they changed since the last report |

## 3.14. Configuration

- `configs/models.yaml`: per kind, the adapter, runtime and options (precision included).
- `configs/profiles/*.yaml`: cost-model coefficients per GPU, with how they were measured (`source`).
- Run options (budget, workers, policy switches, trace) on the CLI; a bench run writes its full resolved config (with the server's `/info`) next to its event log. `serve --events` and `parse --events` write the event log only.
- Policy switches instead of separate policies: `order={fifo,edf}`, `batch={fixed,memory}`, `residency={all,lru,lookahead}`, `oom={basic,recover}`, `placement={shared,fixed}`. Baselines are named combinations (`BASELINES`: B0, B1, P; §4.3 of 04-experiments); `replay --set switch=value` overrides one switch.

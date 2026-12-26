# 3. Design

## 3.1. Planner interface (sans-I/O)

```python
class Planner:
    def __init__(self, workflow, profiles, use, workers, policies)
    def submit(self, job, now_ns)
    def on_result(self, result, now_ns)
    def step(self, now_ns) -> list[Command]        # one command per idle worker
    def take_ready(self) -> list[PageOutputs]      # pages whose tasks are all done
    def extend_page(self, page_id, requests)       # assembly needs more tasks
    def complete_page(self, page_id, now_ns)       # assembled: the page is done
    def fail_job(self, job_id, reason, now_ns)
    def worker_restarted(self, worker_id, now_ns)
    def command_dropped(self, worker_id)           # not sent: its jobs failed
    def take_events(self) -> list[Event]
    idle, running, can_progress
    def queued(self) -> dict[TaskKind, int]
    def describe(self) -> dict                     # state dump, for a stall
```

- The planner never reads a clock: every input carries its time.
- For each idle worker the ordering chooses a kind with work among those it may run. If its model is not resident, the planner loads it, evicting a model first if needed.
- Batching then selects a batch from the front of the kind's queue. If the head alone is not expected to fit, a model is evicted first; with nothing left to evict the head runs anyway. If the model can never fit, the head's job fails.
- Commands, one at a time per worker: `Load(worker, model)`, `Evict(worker, model)`, `Run(worker, model, tasks)`.
- Results: `Loaded`, `Evicted`, `RunDone`, `RunOom`, `LoadOom`, `WorkerDied` (`core/commands.py`).
- The workflow (§3.12) creates the children of a finished task: regions from layout, lines from detection. A region or line outside the page, or a line under a pixel high or wide, gets no task.
- Policies are strategies in `planner/policies.py` and `planner/placement.py`. A new policy is a new class, without a branch in the planner. §3.14 lists the switches.

## 3.2. State

- Per job: pages, deadline, pages left. Per page: outstanding tasks and results. Per kind: a ready queue. The job book (`planner/jobs.py`) keeps these.
- Per worker: budget, overhead outside the allocator, resident models, running command, kinds it may run. Resident memory is counted with the **profiled** weights, since device readings lag on WSL2.
- Learned: which kinds create which; after OOMs, memory floors per input, batch caps, ceilings and activation scales per model, and load floors per worker.

## 3.3. Cost model

Per model, linear in the batch:

- weights: `weights_bytes`; load time `load_ns`, evict time `evict_ns`;
- activations: `act_base + act_per_item × n + act_per_px × padded_px`;
- run time: `run_base + run_per_item × n + run_per_px × padded_px + run_per_out × max_out`.

`max_out` is the longest output in the batch (tokens), which dominates autoregressive models.

`padded_px` follows the resize rule the adapter declares: text detection caps the longest side; text recognition scales lines to height 48 and pads them to the widest in the batch. Layout, table and formula resize every input to one size (800×800, 488×488 and 768×768) and declare no rule; for them it is the raw area of the crops, a measure of how much the input holds.

The planner reads the weights, the activation terms and the load time. Run and evict times are for reporting only.

**Profiling tool** (`schedocr profile`, `profiling/`). It drives one worker through the worker's own code:

1. *Inputs*: real pages in random order (fixed seed), 10 at a time, until at least 30 are read and every kind has at least 24 inputs.
2. *Load cost*: load/evict cycles; weights = device memory after the load minus before.
3. *Run cost*: about 18 batches of similar-size inputs, over the batch sizes up to the adapter's `max_batch` and the range of input sizes. Activation = device memory after the run minus before. Batches that hit OOM are left out.
4. *Fit*: non-negative least squares on relative error. The profile's `max_batch` is the largest size that still raises the *fitted* throughput of a typical input by ≥ 5 %.
5. *Context*: device memory held with no model loaded, after models have run.

`--context-only` updates only the context of an existing profile, `--kind` only some kinds. Memory is read from NVML, which also counts what is outside Paddle's allocator, after 0.5 s because readings lag on WSL2. Profiling runs under a 12 GiB budget (300 MiB of it assumed outside the allocator). The raw samples are kept in `<profile>.samples.jsonl`.

## 3.4. Ordering: EDF

- A job's deadline is arrival + 10 s + 5 s × pages (`Slo` in `core/jobs.py`), set by whoever accepts the job.
- Within a kind, tasks are taken by their job's deadline (ties: arrival).
- An idle worker runs the kind with the earliest deadline among those it may run, except that a resident kind goes first if its head's deadline is within the load time of the earliest head's model.
- So `order=edf` is two mechanisms, deadline order and the preference for a resident model, and the E2 cell without EDF removes both. `order=fifo` takes the earliest arrival whatever its load costs; jobs that arrive at the same instant interleave page by page.
- The preference bounds how far apart the two deadlines are, but not how much work goes first, so all pages of a long job can be open at once. The server therefore limits a job's pixels (`MAX_JOB_PIXELS`, §3.15).

## 3.5. Batching: memory-aware

- The head of the queue leads the batch. Mates come from the first 4 × min(`max_batch`, OOM cap) tasks of the queue, closest `padded_px` first, because padding costs memory and time.
- Mates are added up to `max_batch` and the OOM cap, while the activation estimate × the model's learned scale fits the free budget (budget − overhead − resident weights).
- An input with a floor (§3.7) always runs alone, with fixed batches too.

## 3.6. Residency

- A model is loaded when the chosen kind needs it. If the budget is short, the resident model needed furthest in the future is evicted (Belady-like lookahead), never one with a running batch.
- A model's next use is the head of its kind's queue or, with an empty queue, the earliest queued or running task of a kind seen to create its kind. Models with neither go first. Ties go to the larger model.
- Only one level of creation is looked at (§3.15).

## 3.7. OOM recovery

`oom=basic` (B0, B1): a batch OOM requeues the batch and halves the model's batch cap for the rest of the run. A single-input OOM fails its job.

`oom=recover` (P):

**Batch OOM (n > 1).** All tasks are requeued, and two things change for the model:

- *Batch cap.* It becomes n / 2, unless it is already lower, and grows back by one with each batch that succeeds at the cap. If the batch failed with all the room the worker can give the model, the cap never reaches n again (the *ceiling*).
- *Activation scale.* It becomes at least 1.1 × free memory / estimate of the failed batch, so memory-aware batching would not choose that batch again. This corrects for a decoder's activations growing with its outputs, which the profile does not see: formula batches of 4 failed on a 4 GiB worker where the profile said 7 fit. One failure at most doubles the scale (`SCALE_STEP`), and it never comes down (§3.15).

A batch whose estimate just fits is admitted without a margin, so early OOMs near the limit are expected.

**Single-input OOM.** The free memory becomes that input's floor and the task is requeued. The planner runs the input again only with more free memory than its floor: it evicts first, and runs it anyway only when nothing can be evicted.

- The floor grows ×1.25 on repeat, capped below the most room the worker can give. It holds for all workers, so the planner refuses workers with different budgets or overheads.
- An OOM with all the room the worker can give may be transient, so the input is tried once more; a second such OOM fails its job.
- An input that runs out of memory alone 8 times (`MAX_INPUT_OOMS`) fails its job in any case.

**Load OOM** (the weights, or the warm-up input run right after them; any `oom` policy). The free memory becomes the model's load floor on that worker, and it is loaded there again only with more. At the most room the worker can give, it is tried once more. After a second OOM its work waits for another live worker that can load it; with none, it fails. A successful load or a restart clears the floor.

All pages of a job are registered before any of its tasks is queued, so failing a job while it is submitted cannot orphan pages.

## 3.8. Removed: output-length prediction

Dropped with its experiment (D-15). A batch's run time still grows with its longest output; the planner does not predict it.

## 3.9. Removed: admission control

Dropped with its experiment (D-21). Every job that arrives is accepted.

## 3.10. Placement on several workers (C3)

With `N ≥ 2` workers on one GPU, each has its own budget (`2×4` is two workers of 4 GiB) and a set of kinds, decided at start (`planner/placement.py`):

- `shared`: every worker runs every kind and loads its own copy of the models it uses.
- `fixed`: the autoregressive kinds (formula, table) on the first worker, everything else on the others, so layout and text detection never wait behind long decoder batches.

Every budget must hold each model alone, or the planner refuses to start: any worker may have to run any kind. When a worker dies, each kind only it ran goes to the live worker with the fewest kinds, and comes back once it is restarted (`planner/coverage.py`). Every assignment is a `placement` event.

An automatic placement did not beat `shared` and was removed (D-19).

## 3.11. Worker

- One process, one CUDA context, one runtime (§3.12), one VRAM budget enforced by that runtime.
- Per batch it reports times, output lengths and two memory figures: the device reading (the whole device on WSL2), and the allocator's high-water mark, which is exact and per process but leaves out predictor and library workspaces.
- **Start-up**: the worker loads and unloads one model before it answers the node's first `Ping`, and the run clock starts only when every worker is ready. The first model of a process pays ~10 s of one-off costs.
- **Inputs**: the workflow cuts each task's input from its page: the page itself, a box crop, or a perspective crop for a text line, turned by 90° when its height is at least 1.5 × its width. Page images stay cached until released.
- **Protocol** (`worker/protocol.py`): strict request/reply over ZeroMQ. `Request(command, put, drop)` is answered by the command's result, `Ping` by `Ready`; `Stop` has no reply. Page images travel with the first `Run` that needs them, and pages to release with the next request, so an idle worker keeps the images of its last pages in host memory. Messages are pickled, so the `ipc://` socket lies in a directory that only the node's user can enter.
- **Failure** (the consequences are in 02-architecture §2.5):
  - Any error other than `OutOfMemory` is fatal: the worker replies `WorkerDied(reason)` and exits. One that ends without a word is noticed from its process state. If a request finds the process already gone (`sent=False`), none of its tasks is suspected.
  - A restart does not block the loop. A process that fails to start is recorded as `worker_died` ("did not start: …") and tried again.
  - Workers and assembly processes exit when the node is gone and ignore SIGINT, so a Ctrl-C reaches only the node, which finishes its jobs.

## 3.12. Models, runtimes and workflows

Goal: a new model, runtime, task kind or pipeline is added as new files plus config, without changing the planner, the node loop or existing adapters.

**Task contracts.** Each task kind has a typed input and output, independent of any model:

| Kind | Input | Output |
|---|---|---|
| `layout` | page image | regions: box, class, score, reading order |
| `text_det` | page image (or region) | text-line polygons |
| `text_rec` | line crop | text, confidence |
| `table` | table crop | structure (HTML tokens) and cell polygons |
| `formula` | formula crop | LaTeX |

Every output also carries `output_tokens` (LaTeX characters for a formula, structure tokens for a table, 0 for other kinds), logged per batch as `max_out`. Images are BGR arrays.

**Model adapter** (`models/base.py`, one per model). It has `load(runtime)` with a warm-up run, `unload()` and `run(inputs)`, which raises `OutOfMemory`. Its `spec` holds `max_batch`, the resize rule and `autoregressive`. The profiling tool copies the `spec` into the profile, which is all the planner sees of a model.

**Runtime** (`runtime/base.py`, one per worker process). It enforces the budget, reports memory and returns cached memory to the device. The part of a budget outside the allocator is the profile's idle context plus `RUN_GROWTH_BYTES` (64 MiB, D-14). Another runtime than Paddle brings its own limit (e.g. ONNX Runtime `gpu_mem_limit`, PyTorch per-process memory fraction) and, if its dependencies conflict, its own venv.

**Workflow** (`workflow/base.py`, the page DAG). `start` gives a page's root tasks and `children` the tasks that follow from an output; both are pure and called by the planner. `input_image` cuts a task's input in the worker, and `assembler()` runs in the assembly processes.

**Assembly.** When every task of a page has finished, the page is assembled in a CPU process (`node/assembly.py`). The result is a `PageDocument`, or `NeedsTasks(requests)`: tasks that assembly needs and nobody scheduled. The planner runs them and the page is assembled again. The last of at most 3 attempts is `final` and must finish with what it has. The page is done only when assembled. An assembly error fails the job.

**A parsed page** (`workflow/base.py`) is its Markdown, its blocks in reading order and its figures (JPEG, by name). A block has the workflow's own `label` and a `role` common to all workflows: title, heading, text, lines, table, formula, formula number, figure, caption, margin. The web page uses only the role.

**PP-StructureV3's assembler** (`workflow/ppstructure/assemble.py`) reuses the pure-Python layout-parsing code of PaddleX 3.7.2 (~5 s to import, once per process; never Paddle).

- PaddleX calls a text recognizer during assembly, for a line that straddles two blocks and for a block with no detected line. Here that recognizer answers from the page's `assembly` tasks and returns the crops it cannot answer as requests.
- Inputs follow `PPStructureV3.predict` exactly: everything after layout is cut from the page with formula regions painted white, except formula crops and embedded images, which come from the original page. Region boxes are truncated to integers as PaddleX does, since a one-pixel shift of a table crop can change its structure.

**Registry and config.** Adapters, runtimes and workflows register under a name, and `configs/models.yaml` maps each kind to an adapter, a runtime and options. All models in use share one runtime; a catalog that breaks this, or whose adapters cannot be built, is refused before any process starts. `plugins.load_plugins()` imports the built-in plugin modules and those named by `--plugin`.

**Accepting a new model.** A model can be used only when:

1. its adapter passes the **contract checks** (`models/contract.py`, run by `tests/contract/`): outputs match the kind's contract; an over-budget batch raises `OutOfMemory` and the model still works afterwards; a second load/unload cycle leaves no more memory behind than the first, which also creates the CUDA context (~190 MiB); the allocator's peak stays within its limit;
2. a **profile** exists for it on the target GPU. Without one the planner refuses the model.

| To add | New files | Existing code changed |
|---|---|---|
| Another model for a kind | adapter, line in `configs/models.yaml`, profile | `plugins.BUILTIN`, if its module is new (or `--plugin module`) |
| Another runtime | runtime, adapters for it | `plugins.BUILTIN`; `runtime/checks.py`, since `check-budget` knows only Paddle's |
| Another task kind | adapter, profile | `core/kinds.py`, `core/contracts.py`, `models/contract.py`, a workflow that creates it; optional: its place on the Engine page (`web/engine.js`) |
| Another pipeline | workflow: tasks, and an assembler that gives each block its role | `plugins.BUILTIN` |

## 3.13. Events

Every record has `ev`, `ts_ns` (from the start of the run) and `run_id`; `*_ns` are nanoseconds, `*_bytes` bytes.

| Event | Fields |
|---|---|
| `run_start`, `run_end` | none |
| `job_arrived` | `job`, `pages`, `arrival_ns` (when it was accepted; the event is when it was planned), `deadline_ns` |
| `load`, `evict` | `worker`, `model`, `time_ns`; a load also `weights_bytes` |
| `batch_start` | `worker`, `model`, `size` as planned, `room_bytes` (free memory). If a job fails meanwhile the batch may be dropped or trimmed, with no `batch_done` or a smaller one |
| `batch_done` | `worker`, `model`, `size`; `wall_ns`, `compute_ns`, `input_ns`; `peak_bytes` (the device), `reserved_peak_bytes` (the allocator); `max_out` |
| `oom` | `worker`, `model`, `size` (0: a load), `room_bytes` |
| `placement` | `workers`: the kinds each runs |
| `assembly` | `page`, `attempt`, `time_ns`, `more_tasks` it asked for |
| `page_done` | `page`, `job`, `latency_ns` |
| `job_done` | `job`, `latency_ns`, `on_time` |
| `job_failed` | `job`, `latency_ns`, `reason` |
| `worker_died`, `worker_restarted` | `worker`; a death also `reason` |
| `stalled` | `state`: the planner's; the run then stops |
| `queues` | `tasks` waiting, per kind; pages `assembling` and `to_assemble` (waiting for a process). On change, at most once a second (`QUEUES_EVERY_NS`), and at the end of the run |

## 3.14. Configuration

- `configs/models.yaml`: per kind, the adapter, runtime and options (precision included).
- `configs/profiles/*.yaml`: cost-model coefficients per GPU, with how they were measured (`source`).
- Policy switches: `order={fifo,edf}`, `batch={fixed,memory}`, `residency={all,lru,lookahead}`, `oom={basic,recover}`, `placement={shared,fixed}`.
- Named combinations (`BASELINES`), all with `placement=shared`: `B0` = fifo + fixed + all + basic, `B1` = fifo + fixed + lru + basic, `P` = edf + memory + lookahead + recover.
- Budget, workers, switches and trace are CLI options. A bench run writes its resolved config next to its event log; `serve --events` and `parse --events` write the event log only.

## 3.15. Known limits

The first two matter most in use.

- **An urgent job may wait for a long one's work on the resident model** (§3.4). If its next model must load, and the long job is due within that load time, all of the long job's work on the resident model goes first. That can take much longer than the load it saves and make the urgent job late. How often it did in E1–E3 was not measured.
- **All page images of a job may be in memory at once,** in the node and in each worker, because layout runs over the whole document before the next model is loaded. A job is limited to 1000 megapixels for this, about 500 A4 pages and 3 GB of host memory in each process. The limit is per job, so long jobs with close deadlines add up. `parse` has no limit.
- Bounding the work that may go first (pages open at a time, or run time ahead of the urgent head) would remove both. It changes the planner that E1–E3 measured, so it is left as the next step (05-plan §5.5).
- Every job is accepted (D-21): overload shows as late jobs, and EDF goes on serving jobs that are already late.
- Jobs and results live in the server's memory and temporary folder: a restart loses them. There is no login.
- Lookahead sees one level of creation (§3.6). Text recognition, two below layout, has no known need while pages wait for layout, so it is evicted early.
- A model's activation scale never comes down (§3.7): a transient OOM makes its later batches smaller for good. A model that runs one input at a time (text detection) learns no scale, only floors per input, so the next large page is underestimated again.
- Whether a model fits counts its weights, without the warm-up input that runs right after a load (§3.7). No run so far had a load OOM.
- The node loop waits for each page image a worker needs, one after another (150 s at most each; seconds in all for a batch of crowded PDF pages), and while a dead worker's process is stopped (about 15 s at most). Nothing else moves meanwhile.
- With one worker, two jobs that hang a batch within an hour stop the server (02-architecture §2.5).
- Under WSL2 the memory of one process cannot be read. Budgets are enforced by the allocator, and what lies outside it is measured once, by the profile (07-environment §7.2).

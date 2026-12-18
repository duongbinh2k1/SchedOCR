# 2. Architecture

## 2.1. Overview (one node)

```
 clients / trace replay
        │  submit(job: pages, deadline)
        ▼
┌──────────────────────────── node process ────────────────────────────┐
│  Intake ──► Render pool (CPU) ──► page images                        │
│                                   │                                  │
│                         ┌─────────▼──────────┐                       │
│                         │      Planner       │  pure logic:          │
│                         │  order · batch ·   │  events in,           │
│                         │  residency · OOM · │  commands out         │
│                         │  placement · admit │                       │
│                         └──┬─────────────▲───┘                       │
│                  commands  │             │ results / OOM / timing    │
│                         ┌──▼─────────────┴───┐                       │
│                         │  Worker transport  │  ZeroMQ               │
│                         └──┬──────────────┬──┘                       │
│  Assembly pool (CPU) ◄── page results     │                          │
│        │ Markdown / JSON                  │                          │
└────────┼──────────────────────────────────┼──────────────────────────┘
         ▼                                  │
     job results          ┌─────────────────┴──────────────┐
                          ▼                                ▼
                 ┌─────────────────┐              ┌─────────────────┐
                 │ GPU worker 0    │     ...      │ GPU worker N-1  │
                 │ budget B/N      │              │ budget B/N      │
                 │ runtime+adapters│              │ runtime+adapters│
                 └─────────────────┘              └─────────────────┘
                          └──────────── one GPU ───────────┘
```

The node is **centralized**: one planner owns every decision for one GPU. That is the main system (RQ1–RQ3). Several GPUs are handled in phase 2 by a dispatcher above unchanged nodes (§2.6).

## 2.2. Components

| Component | Process | Responsibility |
|---|---|---|
| Intake | node | Accepts jobs (in-process for trace replay; HTTP in phase 2), stamps arrival time and deadline, applies admission control (planner decision) |
| Render pool | CPU threads | Page sizes from the document header at intake (PDF via PyMuPDF, images via Pillow); decoding started when a job is submitted, off the loop; an image is held only while its page is in flight |
| Planner | node (library) | All scheduling decisions. No I/O, no clock, no Paddle: driven by events, returns commands |
| Node loop | node | The only place with I/O: feeds events (arrivals, results, timer ticks) to the planner, sends its commands to workers through a `WorkerPool` (worker processes over ZeroMQ, or in-process workers for tests), hands finished pages to assembly, writes the event log |
| Worker transport | node ↔ workers | ZeroMQ request/reply per worker; images are sent once per page and referenced by id afterwards |
| GPU worker | one process per budget | Hosts one runtime and the model adapters; loads, evicts and runs models; one command at a time; reports run time, peak memory, output tokens and OOM per batch |
| Assembly pool | CPU processes | Assembles a page whose tasks are done into Markdown and blocks (the workflow's assembler), off the GPU loop; may ask the planner for more tasks on the page |
| Bench | separate CLI | Trace generation, replay, the post-run memory check, metric extraction from the event log, the trace-driven dispatcher run |

## 2.3. Page workflow

```
page ─┬─► layout ──► regions ─┬─► table crops ──► table ─────────┐
      │                        └─► formula crops ──► formula ─────┤
      └─► text_det ──► lines ──► text_rec ────────────────────────┴─► assembly ──► page done
```

`layout` and `text_det` are the **head kinds**: every page needs them before anything else can start. Layout runs first; text detection follows on the whole page with the formula regions painted white, as in the reference pipeline. Their batches are short (tens to a hundred-odd milliseconds). `formula` (and, rarely, `table`) are **long-batch kinds**: autoregressive decoders whose batch time grows with the longest output in the batch. The planner learns which kinds create which, so residency can anticipate work that does not exist yet. The graph itself is a pluggable workflow, and each kind's model a pluggable adapter on a pluggable runtime (03-design §3.12); PP-StructureV3 on Paddle is the first implementation.

## 2.4. VRAM budgets

- Each worker has its own budget (the experiment variable; `--budget-gib` is per worker), so `N` workers use `N` × budget.
- A worker's budget = CUDA context and other memory outside the allocator (measured idle, ~200–230 MiB, plus 64 MiB for its growth while running, D-14) + Paddle allocator limit (`FLAGS_gpu_memory_limit_mb`). Paddle raises `MemoryError` at the limit; the model keeps working afterwards.
- The planner keeps its own account of each worker's memory: resident weights + the activation estimate of the running batch, from the cost model. It never issues a command its estimate says will not fit.
- `FLAGS_gpu_allocator_retry_time=1`: by default Paddle waits 10 s for memory to be freed after a failed allocation, which stalls the GPU on every OOM.
- The budget is an experimental control (it lets one GPU stand for smaller GPUs and for co-located tenants); it is not itself a contribution.

## 2.5. Failure handling on one node

- **OOM in a batch:** the worker reports it; the planner halves the batch cap for that kind and requeues the tasks (not counted as a retry). A single input that OOMs gets a per-input memory floor; only a job with an input that cannot fit an empty worker fails, with a reason.
- **Worker crash** (e.g. an unrecoverable CUDA error): the node restarts the worker; its in-flight tasks are requeued once, then the job fails.
- **Stall detection:** if nothing progresses for a fixed time while work is pending, the node dumps the planner state and stops the run with an error, instead of hanging.

## 2.6. Phase 2: several GPUs

```
                 clients
                    │ HTTP
            ┌───────▼────────┐
            │   Dispatcher   │  routes jobs; holds no VRAM state of its own
            └──┬─────┬─────┬─┘
     job / state│     │     │
        ┌───────▼┐ ┌──▼─────┐ ┌▼───────┐
        │ node 1 │ │ node 2 │ │ node 3 │   each = §2.1 unchanged
        └────────┘ └────────┘ └────────┘
```

- **Node state report** (every ~1 s): live workers; admitted jobs with deadline and pages left; measured GPU time per page; load time of the first models if none is resident.
- **Routing:** a job goes to the node expected to finish it earliest given that state: load time if cold, plus the pages due before it and its own pages at the node's measured page time, per live worker. It does not look at a job's content. Baselines: round-robin, least-loaded (pages left).
- **Failure demo:** a node that misses heartbeats is marked dead; its unfinished jobs are re-routed (a page is idempotent: re-running it is safe). The dispatcher is a single instance; a restarted dispatcher (`schedocr dispatch --resume`) rebuilds state from its own event log (jobs ended) and node reports (jobs held); nodes resend endings until acknowledged. No consensus or replicated dispatcher.
- **Deployment:** rented GPU machines (Linux, not WSL2). Kubernetes only if it costs little: one pod per node, the GPU per pod from the device plugin; the per-worker budget still comes from the allocator limit, since Kubernetes cannot limit VRAM on a shared consumer GPU.

## 2.7. Observability

Every decision and outcome is an event in a JSONL log (arrival, admission, batch start/done with timing and peak memory, load, evict, OOM, placement, page done, job done). All metrics in reports are computed from this log by the bench tools; nothing is measured by hand.

## 2.8. Code layout

```
src/schedocr/
  core/        shared vocabulary: ids, units, task kinds, jobs/pages/tasks, task contracts,
               commands and results, errors, event names            (pure)
  config/      loading configs/models.yaml and profiles into core types
  planner/     the planner: state, cost model, ordering, batching, residency, OOM,
               placement, admission                                   (pure)
  workflow/    Workflow protocol and the PP-StructureV3 workflow (task expansion is pure;
               assembly to Markdown/JSON lives in workflow/*/assemble.py, CPU only)
  models/      ModelAdapter protocol, adapter registry, adapters per runtime
  runtime/     Runtime protocol, runtime registry, Paddle runtime, budget check
  worker/      GPU worker process: command loop over a runtime and adapters
  node/        node loop, ZeroMQ transport, intake, render and assembly pools, stall detection
  dispatch/    phase 2 dispatcher: node state, routing, re-routing        (pure)
  cluster/     dispatcher ↔ node messages and the ZeroMQ link
  profiling/   profiling tool: sweeps → profile YAML
  bench/       traces, replay, memory check, metrics from event logs, dispatcher run
  lifecycle.py child processes exit when their parent is gone
  eventlog.py  JSONL event log writer and reader (event names live in core)
  plugins.py   the built-in plugin modules, imported once by entry points
  cli.py       command-line entry points
tests/
  unit/        pure modules, fake clock and profiles
  contract/    adapter and runtime contract suite (marked gpu)
  integration/ worker and node end to end (marked gpu)
configs/       models.yaml, profiles/
```

Dependency rule: `core` imports nothing from the package; `planner` imports only `core` and the pure part of `workflow`; nothing below `node` imports `node`. `planner`, `core` and the pure part of `workflow` must not import a runtime, ZeroMQ, `time` or do I/O. A unit test enforces it.

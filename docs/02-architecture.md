# 2. Architecture

## 2.1. Overview (one node)

```
 Web page (server/web), other HTTP clients, or the bench replaying a trace
        │  POST /jobs (files) → job id;  GET /jobs/{id}/result → documents
        ▼
┌──────────────────────────── node process ────────────────────────────┐
│  HTTP server ──► job queue ──► node loop        /metrics ◄── sinks   │
│  Render pool (CPU) ──► page images                                   │
│                                   │                                  │
│                         ┌─────────▼──────────┐                       │
│                         │      Planner       │  pure logic:          │
│                         │  order · batch ·   │  events in,           │
│                         │  residency · OOM · │  commands out         │
│                         │  placement         │                       │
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

The node is **centralized**: one planner owns every decision for one GPU (Q1, Q2). Several GPUs are out of scope (D-20).

## 2.2. Components

| Component | Process | Responsibility |
|---|---|---|
| HTTP server | node, main thread | `schedocr serve` (`server/`): accepts a job's files, stamps its arrival when the request comes in and its deadline (`Slo`), measures its pages from the file headers, queues it; answers status and results; `/ready`, `/info`, `/metrics` |
| Web interface | the browser | `server/web/` (plain HTML, CSS and JavaScript, no build step; D-29): sends files, lists the jobs, shows each page with its blocks marked next to what was read, and what the engine is doing. Its page images are drawn in processes of their own (`server/views.py`), so that nobody looking at a page holds up the node. It uses the HTTP API and `/metrics` only, like any client |
| Spool | node | The files of the jobs the server holds (`server/spool.py`): the uploads, needed while a job runs, and the figures cut from its pages. A done job's stay, so its pages can be looked at, until the job is dropped or the done jobs' files take more than `--keep-files-gib` (oldest first); a failed job's go at once |
| Job source | node | Gives the loop the jobs due now (`node/sources.py`): the server's queue, or a schedule known in advance (`parse`) |
| Sinks | node | Where events and finished pages go (the protocol and the event log in `node/sinks.py`): the document writer (`node/output.py`), the server's job store (`server/jobs.py`), the Prometheus metrics (`server/metrics.py`), the server log's notable events (`server/run.py`) |
| Render pool | CPU threads | Page sizes from the document header at intake (PDF via PyMuPDF, images via Pillow; `pages.py`); decoding off the loop (`node/images.py`), read ahead in arrival order (at most 16 pages not yet asked for) and, for a page a worker needs that is not decoding yet, in threads of their own rather than behind the read-ahead; an image is held only while its page is in flight |
| Planner | node (library) | All scheduling decisions. No I/O, no clock, no Paddle: driven by events, returns commands |
| Node loop | node, own thread | Feeds events (arrivals, results, timer ticks) to the planner, sends its commands to workers through a `WorkerPool` (worker processes over ZeroMQ, or in-process workers for tests), hands finished pages to assembly, every event and document to the sinks. `node/build.py` starts a node (planner, workers, assembly) from a `NodeConfig` and warms it up |
| Worker transport | node ↔ workers | ZeroMQ request/reply per worker; images are sent once per page and referenced by id afterwards |
| GPU worker | one process per budget | Hosts one runtime and the model adapters; loads, evicts and runs models; one command at a time; reports run time, peak memory, output tokens and OOM per batch |
| Assembly pool | CPU processes | Assembles a page whose tasks are done into Markdown and blocks (the workflow's assembler), off the GPU loop; may ask the planner for more tasks on the page |
| Bench | separate package and CLI (`schedocr_bench`, `schedocr-bench`) | For measurements only, a client of the product: trace generation; a run starts one `schedocr serve` and replays a trace against it over HTTP (open loop); the memory check, metrics from the event log, reports, MLflow logging. The product never imports it |

## 2.3. Page workflow

```
page ──► layout ──► regions ─┬─► table crops ──► table ─────────────────────────┐
                              ├─► formula crops ──► formula ─────────────────────┤
                              └─► text_det (whole page, formulas white) ──► lines │
                                       ──► text_rec ─────────────────────────────┴─► assembly ──► page done
```

`layout` and `text_det` are the **head kinds**: every page needs them before anything else can start. Layout runs first; text detection follows on the whole page with the formula regions painted white, as in the reference pipeline. Their batches are short (tens to a hundred-odd milliseconds). `formula` and `table` are **autoregressive** decoders (`spec.autoregressive`): their batch time grows with the longest output in the batch. The planner learns which kinds create which, so residency can anticipate work that does not exist yet. The graph itself is a pluggable workflow, and each kind's model a pluggable adapter on a pluggable runtime (03-design §3.12); PP-StructureV3 on Paddle is the first implementation.

## 2.4. VRAM budgets

- Each worker has its own budget (the experiment variable; `--budget-gib` is per worker), so `N` workers use `N` × budget.
- A worker's budget = CUDA context and other memory outside the allocator (measured idle, ~200–230 MiB, plus 64 MiB for its growth while running, D-14) + Paddle allocator limit (`FLAGS_gpu_memory_limit_mb`). Paddle raises `MemoryError` at the limit; the model keeps working afterwards.
- The planner keeps its own account of each worker's memory: the weights of its resident models. A model is loaded only if its weights fit. How large a batch is for the free memory left is the batching policy's choice: memory-aware batching (P) sizes it with the cost model's activation estimate; fixed batching (B0, B1) ignores memory. A head task expected not to fit is still run alone once nothing more can be evicted; the OOM policy decides what a failure then means (03-design §3.1, §3.5, §3.7).
- `FLAGS_gpu_allocator_retry_time=1`: by default Paddle waits 10 s for memory to be freed after a failed allocation, which stalls the GPU on every OOM.
- The budget is an experimental control (it lets one GPU stand for smaller GPUs and for co-located tenants); it is not itself a contribution.

## 2.5. Failure handling on one node

- **OOM in a batch:** the worker reports it and the tasks are requeued (not counted as a retry). With OOM recovery (P) the planner halves the batch cap for that model; a single input that runs out of memory alone gets a memory floor and runs again only with more room; its job fails, with a reason, once the input has run out of memory twice with all the room the worker can give it, or alone 8 times. With basic OOM handling (B0, B1) a single input that runs out of memory fails its job.
- **OOM while loading a model:** the worker reports it with nothing of the model left loaded; the planner loads it again only with more free memory, or, when the worker cannot give it more, tries once more; after a second failure there the work goes to another worker of the kind, or fails if there is none (§3.7).
- **Assembly process crash:** every assembly queued in that process pool fails with it (the pool breaks as a whole); each of those pages is assembled once more alone, one after another, with nothing else in flight, in fresh processes (started without a warm-up, so they pay the assembler's import), and a page whose assembly dies a second time fails its job; one that comes through alone is cleared. Ready pages wait meanwhile, so throughput drops for that stretch.
- **Worker crash** (e.g. an unrecoverable CUDA error): the node restarts the worker (at most 3 times in any hour; past that it stays down and its kinds move to live workers); its in-flight tasks are requeued once, then run alone, and a second crash fails their job.
- **Hang:** a page's assembly has 120 s (`ASSEMBLY_TIMEOUT_S`; at most 8 s in E0–E3), a worker's batch 600 s (`COMMAND_TIMEOUT_S`; the longest took 37 s), a model load 900 s (`LOAD_TIMEOUT_S`; the first one may have to download the weights; a load that hangs every time still uses up the worker's restarts within the hour, and the server stops with an error). Past it the process ends itself, with its threads' tracebacks in the server log (`lifecycle.time_limit`: nothing in Python could interrupt a call that hangs in a library), and the node goes on as after a crash. So a hung page costs its job, not the server, also while other work keeps the stall detection quiet. A hung batch uses up two of its worker's three restarts an hour before its job fails, so a server with one worker survives one such job an hour, not two.
- **Stall detection:** if nothing progresses for a fixed time while work is pending, the node dumps the planner state and stops the run with an error, instead of hanging.

## 2.6. Observability

Every decision and outcome is an event in a JSONL log (arrival, batch start/done with timing and peak memory, load, evict, OOM, placement, page done, job done). All metrics in reports are computed from this log by the bench tools; nothing is measured by hand.

## 2.7. Code layout

```
src/schedocr/
  core/        shared vocabulary: ids, units, task kinds, jobs/pages/tasks, task contracts,
               commands and results, errors, event names, model profiles and the cost
               model, adapter specs, registries                      (pure)
  config/      loading configs/models.yaml and profiles into core types
  planner/     the planner: state, ordering, batching, residency, OOM,
               placement                                              (pure)
  workflow/    Workflow protocol and the PP-StructureV3 workflow (task expansion is pure;
               assembly to Markdown/JSON lives in workflow/*/assemble.py, CPU only)
  models/      ModelAdapter protocol, adapter registry, adapters per runtime
  runtime/     Runtime protocol, runtime registry, Paddle runtime, budget check
  worker/      GPU worker process: command loop over a runtime and adapters
  node/        node loop, job sources, sinks (event log, documents), ZeroMQ transport, page
               image and assembly pools, stall detection; build.py starts a node from its config
  profiling/   profiling tool: sweeps → profile YAML
  lifecycle.py child processes exit when their parent is gone
  logs.py      one log format (ISO times) for the server and its child processes
  eventlog.py  JSONL event log writer and reader (event names live in core)
  pages.py     documents (PDF, images) to page sizes and BGR page images
  plugins.py   the built-in plugin modules, imported once by entry points
  server/      HTTP API (starlette), intake, spool, job store, Prometheus metrics; web/ is the
               web interface (KaTeX in web/vendor draws the formulas)
  cli.py       schedocr: serve, parse, profile, env-check, check-budget, version
src/schedocr_bench/  measurement only: dataset, traces, an open-loop HTTP client, replay (one
               server per run), memory check, verdicts, metrics, report, MLflow logging;
               cli.py is schedocr-bench
deploy/        Prometheus, Loki (logs, shipped by Alloy) and Grafana (Docker Compose) for a
               running server (07-environment §7.3)
tests/
  unit/        everything without a GPU: pure modules, and processes on a fake runtime
  contract/    adapter and runtime contract suite (marked gpu)
  integration/ worker and node end to end (marked gpu)
configs/       models.yaml, profiles/
```

Dependency rule: `core` imports nothing from the package; `planner` imports only `core` and the pure part of `workflow`; within `schedocr`, only `node`, `server` and `cli.py` import `node` or `server`, and the bench (`schedocr_bench`, above the product) may import anything of it, never the reverse (a unit test checks the package). `planner`, `core` and the pure part of `workflow` must not import a runtime, ZeroMQ, `time` or do I/O; a unit test enforces that part.

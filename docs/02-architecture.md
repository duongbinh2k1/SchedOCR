# 2. Architecture

## 2.1. Overview (one node)

```
 Web page (server/web), other HTTP clients, or the bench replaying a trace
        │  POST /jobs (files) → job id;  GET /jobs/{id}/result → documents
        ▼
┌──────────────────────────── node process ────────────────────────────┐
│  HTTP server ──► job queue ──► node loop        /metrics ◄── sinks   │
│  Page reader (CPU) ──► page images                                   │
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
| HTTP server | node, main thread | `schedocr serve` (`server/`): accepts a job's files, stamps its arrival when the request comes in and its deadline (`Slo`), measures its pages from the file headers, queues it; answers status and results; a job id names one job for as long as the server runs (D-32); `/ready`, `/info`, `/metrics` |
| Web interface | the browser | `server/web/` (plain HTML, CSS and JavaScript, no build step; D-29): sends files, lists the jobs, shows each page with its blocks marked next to what was read, and what the engine is doing. Its page images are drawn in processes of their own (`server/views.py`), so that nobody looking at a page holds up the node. It uses the HTTP API and `/metrics` only, like any client |
| Spool | node | The files of the jobs the server holds (`server/spool.py`): the uploads, needed while a job runs, and the figures cut from its pages. A done job's stay, so its pages can be looked at, until the job is dropped or the done jobs' files take more than `--keep-files-gib` (oldest first); a failed job's go at once |
| Job source | node | Gives the loop the jobs due now (`node/sources.py`): the server's queue, or a schedule known in advance (`parse`) |
| Sinks | node | Where events and finished pages go (the protocol and the event log in `node/sinks.py`): the document writer (`node/output.py`), the server's job store (`server/jobs.py`), the Prometheus metrics (`server/metrics.py`), the server log's notable events (`server/log.py`) |
| Page reader | CPU threads; for PDFs, processes: 1 for sizes, 2 for pages | Page sizes from the document header at intake (PDF via PyMuPDF, images via Pillow; `pages.py`); decoding off the loop (`node/images.py`), PDFs in processes of their own (`PageReader`: MuPDF holds Python's lock while it draws, and a damaged file may crash it), read ahead in arrival order (at most 16 pages not yet asked for) and, for a page a worker needs that is not decoding yet, in threads of their own rather than behind the read-ahead; an image is held only while its page is in flight |
| Planner | node (library) | All scheduling decisions. No I/O, no clock, no Paddle: driven by events, returns commands |
| Node loop | node, own thread | Feeds events (arrivals, results, timer ticks) to the planner, sends its commands to workers through a `WorkerPool` (worker processes over ZeroMQ, or in-process workers for tests), hands finished pages to assembly, every event and document to the sinks. `node/build.py` starts a node (planner, workers, assembly) from a `NodeConfig` and warms it up |
| Worker transport | node ↔ workers | ZeroMQ request/reply per worker; images are sent once per page and referenced by id afterwards |
| GPU worker | one process per budget | Hosts one runtime and the model adapters; loads, evicts and runs models; one command at a time; reports run time, peak memory, output tokens and OOM per batch |
| Assembly pool | CPU processes | Assembles a page whose tasks are done into Markdown and blocks (the workflow's assembler), off the GPU loop, one page at a time per process; may ask the planner for more tasks on the page |
| Bench | separate package and CLI (`schedocr_bench`, `schedocr-bench`) | For measurements only, a client of the product: trace generation; a run starts one `schedocr serve` and replays a trace against it over HTTP (open loop); making the runs of an experiment, or making them again (`attempt.py`); the checks a run must pass, metrics from the event log, reports, MLflow logging. The product never imports it |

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

One rule covers whatever ends a process or runs out of memory: **the work is tried once more, by itself; if it fails again, its job fails, with the reason, and nothing else does.** (Reading a PDF page is not tried again.)

| What fails | Who notices, and when | What happens | If it happens again |
|---|---|---|---|
| A batch runs out of memory | the worker, at once | its tasks are queued again, and the model's batches get smaller (03-design §3.7) | smaller still, down to single inputs |
| A single input runs out of memory | the worker, at once | `oom=recover` (P): it runs again with more room, or once more if there is no more; `oom=basic` (B0, B1): its job fails | with all the room the worker can give, or 8 times in all: its job fails |
| A model does not load, for lack of memory | the worker, at once | loaded there again only with more room, or once more if there is no more | another worker of the kind takes its work; if there is none, its job fails |
| A worker process ends (a crash, a fatal CUDA error, a time limit) | the pool, within the loop's next pass | another process is started while the others work on; the tasks of the batch are queued again, each to run alone | the job of the task that ended it fails; the worker stays down once it was restarted 3 times within an hour |
| An assembly process ends (a crash, its time limit) | the process's own slot | another process is started, and the page assembled once more there; no other page is touched, though others wait longer | the page's job fails |
| A process that reads PDFs ends (a crash, its time limit) | the process's own slot | the page's job fails (the upload is refused, if it was being measured); not tried again, since pages of other jobs wait for the same processes | |
| An assembler raises an error, or a page image cannot be read | the node loop | its job fails | |
| Nothing moves while work is pending | the node loop, after 300 s (1800 s while a worker runs a command or starts) | the node logs a `stalled` event with the planner's state and stops with an error | |
| No worker is alive and none is starting | the node loop, also when idle | the node stops with an error, so a server never takes a job it cannot run | |
| A file of `--out` or the event log cannot be written (a full disk) | the node loop | the node stops with an error: what it did from then on would not be kept | |

When the node stops with an error, so does the server: it takes no more jobs, gives open requests 5 s, and exits with the error.

**A call that hangs** in a library cannot be interrupted from Python. So such calls run in processes that end themselves past a time limit (`lifecycle.time_limit`), leaving their threads' tracebacks in the server log, and the rows above do the rest: a page's assembly has 120 s, a batch 600 s, a model load 900 s, a PDF page drawn (for the engine or for a person) 60 s. The loop waits for a page image that a worker needs for 150 s. When a job fails, its pages that wait for an assembly process are dropped. What is under way is finished first: an assembly in each process, and up to four PDF pages read ahead. So a document whose pages all hang can hold up others for a few minutes, but not fail them. All limits are in `timeouts.py`, with why each is as long as it is; they depend on one another (a hung page must fail its job before the node takes the silence for a stall), and `tests/unit/test_timeouts.py` checks that they fit.

A load that hangs every time fails no job: it uses up the worker's restarts, and the server stops with an error. For the same reason a server with one worker survives one job an hour that hangs a batch, not two.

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
  workflow/    Workflow protocol, what a parsed page is (base.py), and the PP-StructureV3
               workflow (task expansion is pure; assembly to Markdown and blocks lives in
               workflow/*/assemble.py, CPU only)
  models/      ModelAdapter protocol, adapter registry, adapters per runtime
  runtime/     Runtime protocol, runtime registry, Paddle runtime, budget check, GPU name
  worker/      GPU worker process: command loop over a runtime and adapters
  node/        node loop, job sources, sinks (event log, documents), the worker processes
               and their ZeroMQ sockets (pool.py), page images, assembly; build.py starts a
               node from its config
  profiling/   profiling tool: sweeps → profile YAML
  server/      app.py: the HTTP API, requests to JSON; intake.py: uploads to jobs; jobs.py:
               the queue and the jobs known; spool.py: their files; archive.py, views.py: a
               result as ZIP, page images; metrics.py, log.py: Prometheus, the server's log;
               http.py: uvicorn and the stop signals; run.py puts them together; web/: the
               web interface (KaTeX in web/vendor draws the formulas)
  cli.py       schedocr: serve, parse, profile, env-check, check-budget, version
  processes.py child processes for calls that may crash or hang (assembly, PDFs, page
               views), or that need a fresh one (profiling, the budget check)
  threads.py   threads for calls that may never return (page reading, and one per process above)
  lifecycle.py child processes: they exit with their parent, or past a time limit
  timeouts.py  every time limit of a node (§2.5)
  pages.py     documents (PDF, images) to page sizes and BGR page images; PageReader reads
               PDFs in processes of their own
  plugins.py   the built-in plugin modules, imported once by entry points
  eventlog.py  JSONL event log writer and reader (event names live in core)
  logs.py      one log format (ISO times) for the server and its child processes
src/schedocr_bench/  measurement only: dataset, traces, an open-loop HTTP client, replay (one
               server per run), attempt (a run made once, or again), the memory and CPU
               checks, verdicts, metrics, report, comparison, MLflow logging; rundir.py names
               a run's files; cli.py is schedocr-bench
scripts/       one script per experiment, on lib.sh; the dataset; output quality
deploy/        Prometheus, Loki (logs, shipped by Alloy) and Grafana (Docker Compose) for a
               running server (07-environment §7.3)
tests/
  *.py         what tests share: fakes, planners, nodes and servers to test with
  unit/        everything without a GPU: pure modules, and processes on a fake runtime
  contract/    adapter and runtime contract suite (marked gpu)
  integration/ worker and node end to end (marked gpu)
configs/       models.yaml, profiles/
```

Dependency rule: `core` imports nothing from the package; `planner` imports only `core` and the pure part of `workflow`; within `schedocr`, only `node`, `server` and `cli.py` import `node` or `server`, and the bench (`schedocr_bench`, above the product) may import anything of it, never the reverse (a unit test checks the package). `planner`, `core` and the pure part of `workflow` must not import a runtime, ZeroMQ, `time` or do I/O; a unit test enforces that part.

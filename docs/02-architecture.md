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

The node is **centralized**: one planner makes every decision for one GPU. Several GPUs are out of scope (D-20).

## 2.2. Components

| Component | Process | Responsibility |
|---|---|---|
| HTTP server | node, main thread | `schedocr serve` (`server/`): takes a job's files, measures the pages, stamps arrival and deadline, queues the job; answers status and results, `/ready`, `/info`, `/metrics` |
| Web interface | the browser | `server/web/`, plain HTML, CSS and JavaScript (D-29). Uses only the HTTP API and `/metrics`. Its page images are drawn in separate processes (`server/views.py`), so that viewing a page does not hold up the node |
| Spool | node | `server/spool.py`: the uploads and the figures cut from their pages. A done job's files stay until the job is dropped or done jobs take more than `--keep-files-gib` (oldest first); a failed job's go at once |
| Job source | node | `node/sources.py`: the jobs due now, from the server's queue or from a schedule known in advance (`parse`) |
| Sinks | node | Receive events and finished pages (`node/sinks.py`): document writer (`node/output.py`), job store (`server/jobs.py`), metrics (`server/metrics.py`), server log (`server/log.py`) |
| Page reader | CPU threads; for PDFs, 1 process for sizes and 2 for pages | Page sizes at intake (`pages.py`), decoded pages for the workers (`node/images.py`), at most 16 read ahead. PDFs have processes of their own because MuPDF holds Python's lock while it draws and a damaged file may crash it |
| Planner | node (library) | All scheduling decisions: events in, commands out, no I/O and no clock |
| Node loop | node, own thread | Feeds arrivals, results and timer ticks to the planner, sends its commands to the workers, hands finished pages to assembly, passes events and documents to the sinks. `node/build.py` starts and warms up a node |
| Worker transport | node ↔ workers | ZeroMQ request/reply per worker. Images are sent once per page |
| GPU worker | one process per budget | Loads, evicts and runs models, one command at a time |
| Assembly pool | CPU processes | Turns a page whose tasks are done into Markdown and blocks, one page at a time per process. May ask the planner for more tasks |
| Bench | separate package and CLI (`schedocr_bench`, `schedocr-bench`) | Measurements only: replays a trace over HTTP against one server per run, then checks and reports it. The product never imports it |

## 2.3. Page workflow

```
page ──► layout ──► regions ─┬─► table crops ──► table ─────────────────────────┐
                              ├─► formula crops ──► formula ─────────────────────┤
                              └─► text_det (whole page, formulas white) ──► lines │
                                       ──► text_rec ─────────────────────────────┴─► assembly ──► page done
```

`layout` and `text_det` are the **head kinds**: every page needs them before anything else can start. As in the reference pipeline, text detection runs after layout, on the whole page with the formula regions painted white. Their batches take tens to a hundred-odd milliseconds. `formula` and `table` are **autoregressive** decoders: their batch time grows with the longest output in the batch.

The graph is a pluggable workflow and each kind's model a pluggable adapter on a pluggable runtime (03-design §3.12). PP-StructureV3 on Paddle is the first implementation.

## 2.4. VRAM budgets

- Each worker has its own budget (`--budget-gib` is per worker), so `N` workers use `N` × budget.
- A worker's budget is the memory outside the allocator plus Paddle's allocator limit (`FLAGS_gpu_memory_limit_mb`). The part outside is measured idle (CUDA context and similar, ~200–230 MiB), plus 64 MiB for its growth while running (D-14). At the limit Paddle raises `MemoryError`, and the model keeps working afterwards.
- `FLAGS_gpu_allocator_retry_time=1`: by default Paddle waits 10 s after a failed allocation, which stalls the GPU on every OOM.
- The planner loads a model only if its weights fit beside the resident ones. Memory-aware batching (P) sizes a batch for the remaining memory; fixed batching (B0, B1) ignores memory.
- The budget is an experimental control: it lets one GPU stand for smaller GPUs and for co-located tenants. It is not a contribution.

## 2.5. Failure handling on one node

One rule covers whatever ends a process or runs out of memory: **the work is tried once more, by itself; if it fails again, its job fails with the reason, and nothing else does.** (Reading a PDF page is not tried again.)

| What fails | Who notices, and when | What happens | If it happens again |
|---|---|---|---|
| A batch or an input runs out of memory, or a model does not load for lack of it | the worker, at once | tried again in smaller batches or with more room (03-design §3.7); with `oom=basic` (B0, B1) a single input fails its job at once | its job fails: an input once it has had all the room the worker can give, or after 8 times in all; a model once no other worker can take its work |
| A worker process ends (a crash, a fatal CUDA error, a time limit) | the pool, within the loop's next pass | another process is started while the others work on; the tasks of the batch are queued again, each to run alone | the job of the task that ended it fails; a worker restarted 3 times within an hour stays down |
| An assembly process ends (a crash, its time limit) | the process's own slot | another process is started and assembles the page once more; pages in other processes are not touched | the page's job fails |
| A process that reads PDFs ends (a crash, its time limit) | the process's own slot | the page's job fails, or the upload is refused; not tried again, since pages of other jobs wait for the same processes | |
| An assembler raises an error, or a page image cannot be read | the node loop | its job fails | |
| Nothing moves while work is pending | the node loop, after 300 s (1800 s while a worker runs a command or starts) | the node logs a `stalled` event with the planner's state and stops with an error | |
| No worker is alive and none is starting | the node loop, also when idle | the node stops with an error | |
| A file of `--out` or the event log cannot be written (a full disk) | the node loop | the node stops with an error | |

When the node stops with an error, so does the server: it takes no more jobs, gives open requests 5 s, and exits with the error.

**Calls that hang.** Python cannot interrupt a call that hangs in a library, so such calls run in processes that end themselves past a time limit (`lifecycle.time_limit`), and the table above does the rest. A page's assembly has 120 s, a batch 600 s, a model load 900 s, drawing a PDF page 60 s; the loop waits up to 150 s for a page image. The limits are in `timeouts.py`. They depend on one another, which `tests/unit/test_timeouts.py` checks.

A document whose pages all hang can hold up others for a few minutes, but not fail them. A load that hangs every time fails no job: it uses up the worker's restarts, and the server stops with an error. For the same reason a server with one worker survives one job an hour that hangs a batch, not two.

## 2.6. Observability

Every decision and outcome is an event in a JSONL log (03-design §3.13). The bench computes all reported metrics from this log.

## 2.7. Code layout

```
src/schedocr/
  core/        units, ids, jobs/pages/tasks, task contracts, commands and results, event names,
               profiles and the cost model, registries                (pure)
  config/      loading configs/models.yaml and profiles
  planner/     state, ordering, batching, residency, OOM, placement   (pure)
  workflow/    Workflow protocol, what a parsed page is, PP-StructureV3 (task expansion is
               pure; assembly is in workflow/*/assemble.py)
  models/      ModelAdapter protocol, adapters per runtime
  runtime/     Runtime protocol, Paddle runtime, budget check
  worker/      GPU worker process: command loop over a runtime and adapters
  node/        node loop, job sources, sinks, worker processes (pool.py), page images,
               assembly; build.py starts a node from its config
  profiling/   sweeps → profile YAML
  server/      app.py: the HTTP API; intake.py: uploads to jobs; jobs.py: queue and jobs;
               spool.py: their files; archive.py: a result as ZIP; views.py: page images;
               metrics.py, log.py; http.py: uvicorn and stop signals; run.py: all together;
               web/: the web interface
  cli.py       schedocr: serve, parse, profile, env-check, check-budget, version
  processes.py child processes for calls that may crash or hang
  threads.py   threads for calls that may never return
  lifecycle.py child processes exit with their parent, or past a time limit
  timeouts.py  every time limit of a node (§2.5)
  pages.py     documents (PDF, images) to page sizes and page images
  plugins.py   the built-in plugin modules
  eventlog.py  JSONL event log writer and reader
  logs.py      one log format for the server and its child processes
src/schedocr_bench/  dataset, traces, HTTP client, replay, attempt, checks, verdicts, metrics,
               report, comparison, MLflow logging; rundir.py names a run's files
scripts/       one script per experiment, on lib.sh; the dataset; output quality
deploy/        Prometheus, Loki, Alloy and Grafana (07-environment §7.3)
tests/         unit/ (no GPU), contract/ and integration/ (marked gpu), shared helpers
configs/       models.yaml, profiles/
```

Import rules, checked by a unit test:

- `core` imports nothing from the package; `planner` imports only `core` and the pure part of `workflow`.
- `planner`, `core` and the pure part of `workflow` do no I/O and import no runtime, no ZeroMQ and no `time`.
- Within `schedocr`, only `node`, `server` and `cli.py` import `node` or `server`. The bench may import anything of `schedocr`, never the reverse.

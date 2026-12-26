# 7. Environment

## 7.1. Development machine

- GPU: NVIDIA RTX 5060 Ti 16 GB (Blackwell, sm_120).
- OS: Windows with WSL2 (Linux kernel 6.x); the code runs inside WSL2.
- Software: Python 3.11–3.12; `paddlepaddle-gpu==3.4.0` (CUDA 12.9 build), `paddleocr==3.7.0`, `paddlex[ocr]==3.7.2`. `constraints.txt` has every package at the version the reported runs used; `make setup` and `make setup-paddle` keep to it (`make constraints` writes it anew). PyTorch must never be installed in the same venv.
- Model weights live in `./models` (`PADDLE_PDX_CACHE_HOME`, PaddleX layout `official_models/<name>/`); point elsewhere with `--model-dir` (`parse`, `serve`) or a symlink (GPU tests read `SCHEDOCR_MODEL_DIR`). The directory is not committed.
- Data: OmniDocBench v1.6 in `./data/omnidocbench` (not committed), fetched at the pinned Hugging Face revision by `.venv/bin/python scripts/fetch_dataset.py` (annotations and all 1651 page images).
- GPU tests: `make test-gpu` (contract tests spawn one process per model, since a budget is set once per process). The GPU must be free of other processes.

Using the system (the planner's default policies, P, unless `--policy`/`--set`):

```bash
schedocr parse doc.pdf page.png --out out/ --budget-gib 4      # a batch of files, then exit
schedocr serve --port 8000 --budget-gib 4 --workers 2           # a service, until Ctrl-C
curl -F file=@doc.pdf -F file=@page2.png 'localhost:8000/jobs?id=j1'   # one job, its pages in order
curl localhost:8000/jobs/j1            # state, latency, on time
curl localhost:8000/jobs/j1/result     # Markdown and blocks per page, once done
curl -o j1.zip localhost:8000/jobs/j1/archive   # one Markdown file and its figures
```

**The web interface** is the server's address in a browser (`http://localhost:8000/`). *Documents*: choose or drop files (each its own job, or all the pages of one); a page is shown as the models saw it, with the blocks found marked, next to its text, Markdown or JSON; pointing at either side marks the other. *Engine*: jobs, on-time rate, GPU memory, what waits for which model, the models each worker holds, and the settings; it reads `/metrics`, so it needs no Prometheus, and keeps no history (§7.3 does). Pages of done jobs can be looked at while their files are kept (`--keep-files-gib`, 2 by default; in a folder of the server's own under `--spool`, or the system's temp directory, removed when it stops; a server that was killed or aborted leaves its `schedocr-spool-*` folder, to be removed by hand); the text stays as long as the job. The first document after a start takes longer: models are loaded when first needed. Changes to `server/web/` show once the server is started again.

The API is described at the top of `src/schedocr/server/app.py`. A job is at most 1 GiB, 1000 pages and 1000 megapixels in all (about 500 A4 pages; 03-design §3.4 says why); a TIFF of several pages is refused, not cut to its first. A job's deadline is its arrival + 10 s + 5 s per page by default (`--slo-base-s`, `--slo-per-page-s`; why these numbers: D-04). On the first SIGINT/SIGTERM the server stops taking jobs (`/ready` and new submissions answer 503), finishes those it has while still answering status and result requests, then exits; without `--out`, where results exist only in the server, it first waits (up to 60 s) until every ended job's result has been asked for. A second signal stops the HTTP side (the node finishes its jobs); a third stops waiting for open requests; once HTTP has stopped, a signal aborts at once (the workers exit with the server). A Ctrl-C reaches only the server: workers and assembly processes ignore SIGINT.

Monitoring: `make monitoring` starts Prometheus, Loki and Grafana (§7.3).

Running experiments (`schedocr-bench`, a separate package that drives the product):

```bash
schedocr-bench trace results/traces/mixed_l025.jsonl --jobs 30 --pages-per-s 0.25 --mix mixed
schedocr-bench replay results/traces/mixed_l025.jsonl --out results/runs/mixed_b1_4g --policy B1 --budget-gib 4
schedocr-bench replay results/traces/mixed_l025.jsonl --out results/runs/mixed_p_4g --policy P --budget-gib 4
schedocr-bench report results/runs/mixed_b1_4g results/runs/mixed_p_4g
make mlflow-log && make mlflow-ui      # every run under results/runs into MLflow, then browse it on :5000
```

Output quality (D-28): `scripts/quality.py` scores finished runs with OmniDocBench's own evaluation, from a checkout of it at commit `3b9b0bb6c778fff2a28c9123e2616443f1888296` with a venv of its own (its requirements clash with Paddle's):

```bash
OMNIDOCBENCH=<checkout> OMNIDOCBENCH_PYTHON=<its venv>/bin/python \
  .venv/bin/python scripts/quality.py results/runs/e1/{B0,B1,P}_12g_r1 results/runs/e1/P_4g_r1
```

It writes `results/quality.txt` (a line for every run scored so far) and, per run, `results/quality/<run>/score.json` with the scores, the command, the commit and that of OmniDocBench.

A trace is JSON lines (a `meta` header, then one job per line with its arrival time and pages, paths relative to `--pages-root`). `--each-page-once [--limit N]` makes a trace of one-page jobs. `replay` starts `schedocr serve` on a free port (or `--port`) with the run's configuration, waits for `/ready`, sends every job at its time (open loop), waits until all have ended, then stops the server. A result directory holds one run: `config.json` (resolved configuration and trace header), `events.jsonl`, `pages/<job>/*.md` (named after the source image; figures under `imgs/<page index>/`), `documents.jsonl`, `client.jsonl`/`client.json`, `memory.json`, `server.log` and `verdict.json`; `replay` refuses a directory that already holds a run unless `--overwrite`. `--policy` sets every policy switch (`B0`, `B1`, `P`); `--set switch=value` overrides one (e.g. `--set order=fifo` for an ablation, `--set placement=fixed`). `report` computes the metrics of 04-experiments §4.5 from the event log and writes `metrics.json`. MLflow runs in its own environment (`uv run --with mlflow`), since it would change packages Paddle depends on; its store is `results/mlflow.db`.

## 7.2. WSL2 limits

- **No per-process VRAM in NVML.** WSL2 does not report memory per process, so the budget is enforced inside each worker with Paddle's allocator limit (`FLAGS_gpu_memory_limit_mb`) and checked from whole-GPU NVML readings, taken while the worker is the only GPU process.
- **Sysmem fallback.** When the whole GPU is full, the Windows driver silently spills to system RAM instead of failing. Budgets keep the GPU below capacity, so this only matters for runs that fill the GPU; for those, set "CUDA – Sysmem Fallback Policy" to "Prefer No Sysmem Fallback" in the NVIDIA control panel and restart WSL.
- **`make check-budget`** (`BUDGET_GIB=4` by default) first runs `env-check`, then fills a fresh worker's allocator, limited as `serve` limits it (the default profile's context + 64 MiB outside the allocator; `--profile` for another), in 64 MiB chunks: the allocator must refuse within one chunk of its limit, the worker's device memory (NVML, read again after 1 s because WSL2 readings lag) must stay within the budget + 64 MiB, and the GPU below capacity − 512 MiB. It must pass before every budget experiment.
- Other GPU users (e.g. image-generation tools) must be stopped before experiments; `make env-check` reports GPU processes and free memory.

## 7.3. Monitoring

`make monitoring` starts, with Docker Compose (`deploy/`): Prometheus (`:9090`), Loki with Alloy shipping logs to it, and Grafana (`:3000`, dashboard "SchedOCR node", anonymous viewer; admin to edit, with the password from `GRAFANA_ADMIN_PASSWORD`, default `admin`, taken when its volume is first created). Both listen on 127.0.0.1 only; nothing here is meant for a network. The stack runs apart from any server: its containers restart with Docker and keep their history in named volumes, metrics and logs for 90 days (`docker compose -f deploy/docker-compose.yml down -v` deletes it). It watches one server on port 8000: Prometheus scrapes `/metrics` as `host.docker.internal:8000` every 5 s. Start the server with `schedocr serve --port 8000 --events logs/events.jsonl 2>> logs/server.log` (its stderr holds the server's log and whatever worker and assembly processes or libraries print); for experiments, `PORT=8000 scripts/e<k>.sh ...` has each run's server listen there (its logs are in the run's directory). With Docker Desktop (WSL2) the default `--host 127.0.0.1` is reachable; with Docker Engine on Linux, start the server with the docker bridge address, or `--host 0.0.0.0` on a trusted network only: the API has no authentication and takes uploads up to 1 GiB.

The metrics carry no `_created` series. The figures reported for experiments come from each run's event log, not from Prometheus (a 5 s sampling of counters); the dashboard is for watching a node while it runs.

**Metrics** (`server/metrics.py`; device figures are the whole GPU on WSL2, §7.2):

| Metric | What |
|---|---|
| `schedocr_jobs_in_flight`, `schedocr_jobs_finished_total{outcome}`, `schedocr_jobs_on_time_total`, `schedocr_pages_done_total` | jobs taken and not ended; ended (done, failed); done by their deadline; pages |
| `schedocr_job_latency_seconds{size}`, `schedocr_job_slack_seconds{size}` | latency of done jobs from acceptance; deadline minus end (below 0: late), short (≤ 2 pages) and long jobs |
| `schedocr_queued_tasks{kind}` | tasks waiting for a worker, per kind (from the node's `queues` event, at most once a second) |
| `schedocr_run_info{run,switches,budget_gib,workers}` | what the server runs (`--run-id`, the bench's run name), so stored history tells runs apart |
| `schedocr_pages_assembling`, `schedocr_assembly_processes`, `schedocr_pages_to_assemble`, `schedocr_assembly_seconds` | pages handed to assembly (being assembled, or queued for a free process) and the processes (CPU); pages held back (one assembled alone after its process died); assembly time per attempt |
| `schedocr_worker_busy_seconds_total{worker,activity}` | time a worker spent running batches or loading models |
| `schedocr_batches_total{model}`, `schedocr_batch_items_total{model}`, `schedocr_batch_seconds{model}` | batches, inputs, batch wall time |
| `schedocr_model_loaded{worker,model}` | 1 while the worker holds the model |
| `schedocr_model_loads_total`, `schedocr_model_evictions_total`, `schedocr_ooms_total` (per model; `stage` run or load) | residency changes and out-of-memory errors of batches and of model loads |
| `schedocr_worker_deaths_total`, `schedocr_worker_restarts_total` | worker processes lost and started again |
| `schedocr_worker_allocator_peak_bytes{worker}`, `schedocr_worker_budget_bytes`, `schedocr_workers` | allocator high-water mark per worker during batches (reset as each starts: load-time peaks not in it); budget; worker count |
| `schedocr_gpu_memory_used_bytes`, `schedocr_gpu_memory_total_bytes`, `schedocr_gpu_utilization_ratio` | NVML at scrape time, whole device |
| `schedocr_http_requests_total{route,method,status}`, `schedocr_http_request_seconds{route,method}` | requests answered, by route template (`/jobs/{job}`), and their time to the last byte |

**Reading the dashboard for a bottleneck.** Its rows: overview (serving, jobs in flight, on-time rate, failures, worker deaths, GPU busy, latency, jobs finished per minute, firing alerts), where work waits, workers and GPU, memory, HTTP, logs.

- Overload: jobs in flight keep growing while jobs finished per minute stays flat, and the time left at the deadline goes below 0. Then look at where work waits.
- GPU side short: tasks wait (one kind's queue grows) and the workers are busy near 100 %. "Worker time by model" shows which models take the time; more workers (if memory allows) or a cheaper model for that kind would help.
- Memory short: tasks wait but the workers are not fully busy, with many loads and evictions (models do not stay resident) or OOMs; the allocator high-water mark sits at the allocator limit (the budget less the worker's context and 64 MiB, about 280 MiB below it with the current profile). A larger budget per worker, or fewer kinds per worker (`placement=fixed`), would help.
- CPU side short: the pages handed to assembly stay above the number of assembly processes while the GPU queues are short; more assembly processes (`--assembly-processes`) would help.
- Small batches: a low mean batch size with long queues means memory limits the batch size (see the OOM count) or the work arrives spread over kinds.

**Alerts** (`deploy/prometheus/alerts.yml`; no Alertmanager: they show in Prometheus' `/alerts` and in the dashboard's "Alerts" table): `SchedOCRDown` (no scrape for 2 min; fires between experiment runs too, as each run restarts the server), `WorkerDied`, `NoProgress` (jobs in flight but no page done for 10 min), `FallingBehind` (jobs in flight growing for 15 min, above 10), `LateJobs` (under 80 % on time over 15 min, at least 5 jobs), `RepeatedOoms` (5 in 5 min), `ModelThrashing` (over 2 loads a minute for 10 min), `FailedJobs`.

**Logs.** Alloy ships to Loki every `server.log` and `events.jsonl` under `results/runs/` (bench runs) and `logs/` (a server started as above). Labels: `stream` (`server`, `events`), `run` (`<experiment>/<run>`, or `serve`), `level` (server log) and `ev` (event log). A server log line is `<ISO 8601 time> <level> <logger> <message>`; the access log (logger `schedocr.access`) has one line per request, path with its query string, except those that are polled (`/metrics`, `/ready`, `/info`, `GET /jobs`) unless they fail, a 5xx at WARNING; uvicorn's own messages use the same format; job failures, worker deaths and restarts are logged too (`NotableEvents`); lines without a time (a traceback, output of a library) join the line before. Per-model and per-worker series start at 0 when the server starts, so `rate()` sees their first increments; an HTTP method other than the usual ones is counted as `other`. The dashboard shows the server log and the failure events of the chosen run; any search goes in Grafana's Explore, e.g. `{stream="events", ev="job_failed"}`, `{stream="server"} |= "j42"`, or `{stream="events"} | json | job="j42"` for every event of one job. Event-log lines keep the time Alloy read them (their own times count from the run's start): while Alloy runs, it tails the log, which is written a line at a time, so that is when they happened; lines shipped later (Alloy was down) carry the later time. `--events` starts the file afresh each time the server starts; what Alloy shipped before stays in Loki. Runs the scripts moved aside (`.superseded/`, `.unreported/`, `.crashed/`, `.disturbed/`) are not shipped from then on; lines Alloy read while the run went on stay in Loki under its `run` label (a crashed try and its retry share one). The `run` label is `<experiment>/<run>`, while `schedocr_run_info` has the run alone.

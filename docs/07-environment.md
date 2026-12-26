# 7. Environment

## 7.1. Machine, setup, commands

**The machine of the reported runs:** NVIDIA RTX 5060 Ti 16 GB (Blackwell, sm_120), Windows with WSL2 (Linux kernel 6.x), Python 3.11, `paddlepaddle-gpu==3.4.0` (CUDA 12.9 build), `paddleocr==3.7.0`, `paddlex[ocr]==3.7.2`. `constraints.txt` pins every package to the version of those runs (`make constraints` writes it anew).

**A new machine:**

1. `make setup && make setup-paddle` (they need [uv](https://docs.astral.sh/uv/)): the venv, the package and Paddle for the GPU, about 3 GB (`PADDLE_WHEEL=<file>` for a local one). Never install PyTorch in the same venv.
2. `make env-check`: the GPU is seen and free. `make test`: the tests that need no GPU.
3. Model weights are downloaded to `./models` when first needed (PaddleX layout, `official_models/<name>/`; `--model-dir` or a symlink for another place).
4. `.venv/bin/python scripts/fetch_dataset.py` fetches OmniDocBench v1.6 at the pinned revision into `./data/omnidocbench` (1651 pages). Experiments need it; for a profile any folder of page images will do.
5. If the GPU is another one, make a profile, with the GPU otherwise free:

   ```bash
   .venv/bin/schedocr profile configs/profiles/<gpu>_<date>.yaml --pages data/omnidocbench/images
   ```

   Then make it the default, `PROFILE` in `src/schedocr/config/defaults.py`, which `make check-budget` and the experiment scripts use (`--profile` gives another to a single `serve` or `parse`). A server started on another GPU than the profile's says so in its log.
6. `make check-budget`: Paddle's allocator keeps to a budget here (§7.2).
7. `make test-gpu`, with the GPU free of other processes (reads `SCHEDOCR_MODEL_DIR`).

`models`, `data`, `results` and `logs` are not committed.

**Using the system** (`schedocr` and `schedocr-bench` are in `.venv/bin`; the policies are P unless `--policy`/`--set`):

```bash
schedocr parse doc.pdf page.png --out out/ --budget-gib 4      # a batch of files, then exit
schedocr serve --port 8000 --budget-gib 4 --workers 2           # a service, until Ctrl-C
curl -F file=@doc.pdf -F file=@page2.png 'localhost:8000/jobs?id=j1'   # one job, its pages in order
curl localhost:8000/jobs/j1            # state, latency, on time
curl localhost:8000/jobs/j1/result     # Markdown and blocks per page, once done
curl -o j1.zip localhost:8000/jobs/j1/archive   # one Markdown file and its figures
```

The API is described at the top of `src/schedocr/server/app.py`. What to know when running a server:

- **Limits.** A job is at most 1 GiB, 1000 pages and 1000 megapixels in all (03-design §3.15). A TIFF of several pages is refused.
- **Deadline.** Arrival + 10 s + 5 s per page by default (`--slo-base-s`, `--slo-per-page-s`; D-04).
- **Job ids** are used once for as long as the server runs; a second use answers 409 (D-32).
- **Stopping.** On the first SIGINT/SIGTERM the server refuses new jobs (503, `/ready` too), finishes those it has while still answering requests, then exits. Without `--out` it first waits up to 60 s until every ended job's result has been asked for. A second signal stops the HTTP side, a third stops waiting for open requests, and once HTTP has stopped a signal aborts at once.
- **`--out`** names a new folder; one that holds a `documents.jsonl` is refused, by `parse` too. A script that starts a server needs a new folder each time (`--out documents/$(date +%F-%H%M%S)`).
- **Uploads** of done jobs are kept for viewing (`--keep-files-gib`, 2 by default), in a folder under `--spool` or the system's temp directory that is removed when the server stops. A server that was killed leaves its `schedocr-spool-*` folder behind.

**The web interface** is the server's address in a browser (`http://localhost:8000/`). *Documents* takes files, each its own job or all the pages of one, and shows a page with its blocks marked next to its text, Markdown or JSON. *Engine* shows jobs, on-time rate, GPU memory, what waits for which model, the models each worker holds, and the settings; it keeps no history (§7.3 does). The first document after a start takes longer, since models are loaded when first needed.

**Running experiments** (`schedocr-bench`; the runs of an experiment are made by its script, 04-experiments §4.7):

```bash
schedocr-bench trace results/traces/mixed_l025.jsonl --jobs 30 --pages-per-s 0.25 --mix mixed
schedocr-bench replay results/traces/mixed_l025.jsonl --out results/runs/mixed_b1_4g --policy B1 --budget-gib 4
schedocr-bench replay results/traces/mixed_l025.jsonl --out results/runs/mixed_p_4g --policy P --budget-gib 4
schedocr-bench report results/runs/mixed_b1_4g results/runs/mixed_p_4g
make mlflow-log && make mlflow-ui      # every run under results/runs into MLflow, then browse it on :5000
```

- A trace is JSON lines: a `meta` header, then one job per line with its arrival time and pages (paths relative to `--pages-root`). `--each-page-once [--limit N]` makes a trace of one-page jobs.
- `replay` starts `schedocr serve` on a free port (or `--port`), sends the trace, waits until all jobs have ended and stops the server. It overwrites an earlier run only with `--overwrite`.
- `--policy` sets every policy switch (`B0`, `B1`, `P`); `--set switch=value` overrides one, e.g. `--set order=fifo` or `--set placement=fixed`.
- MLflow runs in its own environment (`uv run --with mlflow`), since it would change packages Paddle depends on. Its store is `results/mlflow.db`.

**Output quality** (D-28): `scripts/quality.py` scores finished runs with OmniDocBench's own evaluation, from a checkout of it at commit `3b9b0bb6c778fff2a28c9123e2616443f1888296` with a venv of its own (its requirements clash with Paddle's):

```bash
OMNIDOCBENCH=<checkout> OMNIDOCBENCH_PYTHON=<its venv>/bin/python \
  .venv/bin/python scripts/quality.py results/runs/e1/{B0,B1,P}_12g_r1 results/runs/e1/P_4g_r1
```

It writes `results/quality.txt` and, per run, `results/quality/<run>/score.json` with the scores, the command and both commits.

## 7.2. WSL2 limits

- **No per-process VRAM in NVML.** The budget is therefore enforced inside each worker with Paddle's allocator limit (`FLAGS_gpu_memory_limit_mb`) and checked from whole-GPU readings while the worker is the only GPU process.
- **Sysmem fallback.** When the GPU is full, the Windows driver silently spills to system RAM instead of failing. This matters only for runs that fill the GPU; for those, set "CUDA – Sysmem Fallback Policy" to "Prefer No Sysmem Fallback" in the NVIDIA control panel and restart WSL.
- **`make check-budget`** (`BUDGET_GIB=4` by default) must pass before every budget experiment. It runs `env-check`, then fills a fresh worker's allocator in 64 MiB chunks, under the limit that `serve` would set. The allocator must refuse within one chunk of its limit, the worker's device memory must stay within the budget + 64 MiB (read again after 1 s, because readings lag), and the GPU below capacity − 512 MiB.
- Stop other GPU users before experiments; `make env-check` reports GPU processes and free memory.

## 7.3. Monitoring

`make monitoring` starts Prometheus (`:9090`), Loki with Alloy shipping logs to it, and Grafana (`:3000`, dashboard "SchedOCR node") with Docker Compose (`deploy/`).

- Prometheus and Grafana listen on 127.0.0.1 only. Anonymous users can view; `admin` can edit, with the password from `GRAFANA_ADMIN_PASSWORD` (default `admin`), taken when the volume is first created.
- Metrics and logs are kept for 90 days in named volumes; `docker compose -f deploy/docker-compose.yml down -v` deletes them.
- Prometheus scrapes one server, `host.docker.internal:8000`, every 5 s. Start it with `schedocr serve --port 8000 --events logs/events.jsonl 2>> logs/server.log`; for experiments, `PORT=8000 scripts/e<k>.sh ...`.
- With Docker Desktop (WSL2) the default `--host 127.0.0.1` is reachable. With Docker Engine on Linux, use the docker bridge address, or `--host 0.0.0.0` on a trusted network only: the API has no authentication and takes uploads up to 1 GiB.

The figures reported for experiments come from each run's event log, never from Prometheus.

**Metrics** (`server/metrics.py`; `/metrics` describes each one):

- Jobs: `schedocr_jobs_in_flight`, `schedocr_jobs_finished_total{outcome}`, `schedocr_jobs_on_time_total`, `schedocr_pages_done_total`, `schedocr_job_latency_seconds{size}`, `schedocr_job_slack_seconds{size}` (deadline minus end; below 0: late). `size` is short (≤ 2 pages) or long.
- Queues and assembly: `schedocr_queued_tasks{kind}`, `schedocr_pages_to_assemble`, `schedocr_pages_assembling`, `schedocr_assembly_processes`, `schedocr_assembly_seconds`.
- Workers: `schedocr_worker_busy_seconds_total{worker,activity}`, `schedocr_worker_deaths_total`, `schedocr_worker_restarts_total`, `schedocr_workers`, `schedocr_worker_budget_bytes`, `schedocr_worker_allocator_peak_bytes{worker}` (during batches; load-time peaks are not in it).
- Models: `schedocr_batches_total{model}`, `schedocr_batch_items_total{model}`, `schedocr_batch_seconds{model}`, `schedocr_model_loaded{worker,model}`, `schedocr_model_loads_total`, `schedocr_model_evictions_total`, `schedocr_ooms_total` (`stage` run or load).
- GPU, the whole device: `schedocr_gpu_memory_used_bytes`, `schedocr_gpu_memory_total_bytes`, `schedocr_gpu_utilization_ratio`.
- HTTP: `schedocr_http_requests_total{route,method,status}`, `schedocr_http_request_seconds{route,method}`.
- What the server runs: `schedocr_run_info{run,switches,budget_gib,workers}` (`--run-id`).

**Finding a bottleneck on the dashboard:**

- *Overload*: jobs in flight keep growing while jobs finished per minute stays flat, and the time left at the deadline goes below 0.
- *GPU short*: one kind's queue grows and the workers are busy near 100 %. "Worker time by model" shows where. More workers or a cheaper model would help.
- *Memory short*: tasks wait but the workers are not fully busy, with many loads, evictions or OOMs, and the allocator high-water mark sits at its limit (about 280 MiB below the budget with the current profile). A larger budget, or fewer kinds per worker (`placement=fixed`), would help.
- *CPU short*: pages wait for assembly while the GPU queues are short. More `--assembly-processes` would help.
- *Small batches* with long queues: memory limits the batch size (see the OOM count), or work arrives spread over kinds.

**Alerts** (`deploy/prometheus/alerts.yml`) show in Prometheus' `/alerts` and in the dashboard; there is no Alertmanager. They are `SchedOCRDown` (no scrape for 2 min; also fires between experiment runs), `WorkerDied`, `NoProgress` (jobs in flight but no page done for 10 min), `FallingBehind` (jobs in flight growing for 15 min, above 10), `LateJobs` (under 80 % on time over 15 min, at least 5 jobs), `RepeatedOoms` (5 in 5 min), `ModelThrashing` (over 2 loads a minute for 10 min) and `FailedJobs`.

**Logs.** Alloy ships every `server.log` and `events.jsonl` under `results/runs/` and `logs/` to Loki.

- *Labels:* `stream` (`server`, `events`), `run` (`<experiment>/<run>`, or `serve`), `level` (server log), `ev` (event log).
- *Server log:* `<ISO 8601 time> <level> <logger> <message>`. The access log (logger `schedocr.access`) has one line per request; polled routes (`/metrics`, `/ready`, `/info`, `GET /jobs`) appear only when they answer 5xx.
- *Event log:* a line carries the time Alloy read it, since its own times count from the run's start.
- *Searching:* the dashboard shows the server log and the failure events of the chosen run. For anything else use Grafana's Explore, e.g. `{stream="events", ev="job_failed"}`, `{stream="server"} |= "j42"`, or `{stream="events"} | json | job="j42"` for every event of one job.

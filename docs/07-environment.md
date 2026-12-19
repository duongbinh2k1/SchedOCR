# 7. Environment

## 7.1. Development machine

- GPU: NVIDIA RTX 5060 Ti 16 GB (Blackwell, sm_120).
- OS: Windows with WSL2 (Linux kernel 6.x); the code runs inside WSL2.
- Software: Python 3.11–3.12; `paddlepaddle-gpu==3.4.0` (CUDA 12.9 build), `paddleocr==3.7.0`, `paddlex[ocr]==3.7.2`. PyTorch must never be installed in the same venv.
- Model weights live in `./models` (`PADDLE_PDX_CACHE_HOME`, PaddleX layout `official_models/<name>/`); point elsewhere with `--model-dir` (`parse`, `serve`) or a symlink (GPU tests read `SCHEDOCR_MODEL_DIR`). The directory is not committed.
- GPU tests: `make test-gpu` (contract tests spawn one process per model, since a budget is set once per process). The GPU must be free of other processes.

Using the system (the planner's default policies, P, unless `--policy`/`--set`):

```bash
schedocr parse doc.pdf page.png --out out/ --budget-gib 4      # a batch of files, then exit
schedocr serve --port 8000 --budget-gib 4 --workers 2           # a service, until Ctrl-C
curl -F file=@doc.pdf -F file=@page2.png 'localhost:8000/jobs?id=j1'   # one job, its pages in order
curl localhost:8000/jobs/j1            # state, latency, on time
curl localhost:8000/jobs/j1/result     # Markdown and blocks per page, once done
```

The API is described at the top of `src/schedocr/server/app.py`. A job's deadline is its arrival + 10 s + 5 s per page. On the first SIGINT/SIGTERM the server stops taking jobs (`/ready` and new submissions answer 503), finishes those it has while still answering status and result requests, then exits; without `--out`, where results exist only in the server, it first waits (up to 60 s) until every ended job's result has been asked for. A second signal stops the HTTP side at once and the node finishes its jobs; a third aborts at once (the workers exit with the server). A Ctrl-C reaches only the server: workers and assembly processes ignore SIGINT.

Monitoring: `make monitoring` starts Prometheus (`:9090`) and Grafana (`:3000`, dashboard "SchedOCR node") with Docker Compose (`deploy/`); Prometheus scrapes `/metrics` of a server on port 8000 as `host.docker.internal:8000` (`schedocr serve --port 8000`; for experiments, `PORT=8000 scripts/e<k>.sh ...` has each run's server listen there): with Docker Desktop (WSL2) the default `--host 127.0.0.1` is reachable; with Docker Engine on Linux, start the server with `--host 0.0.0.0` (or the docker bridge address). Device memory there is the whole GPU (WSL2).

Running experiments (`schedocr-bench`, a separate package that drives the product):

```bash
schedocr-bench trace results/traces/mixed_l025.jsonl --jobs 30 --pages-per-s 0.25 --mix mixed
schedocr-bench replay results/traces/mixed_l025.jsonl --out results/runs/mixed_b1_4g --policy B1 --budget-gib 4
schedocr-bench replay results/traces/mixed_l025.jsonl --out results/runs/mixed_p_4g --policy P --budget-gib 4
schedocr-bench report results/runs/mixed_b1_4g results/runs/mixed_p_4g
make mlflow-log && make mlflow-ui      # every run under results/runs into MLflow, then browse it on :5000
```

A trace is JSON lines (a `meta` header, then one job per line with its arrival time and pages, paths relative to `--pages-root`). `--each-page-once [--limit N]` makes a trace of one-page jobs. `replay` starts `schedocr serve` on a free port (or `--port`) with the run's configuration, waits for `/ready`, sends every job at its time (open loop), waits until all have ended, then stops the server. A result directory holds one run: `config.json` (resolved configuration and trace header), `events.jsonl`, `pages/<job>/*.md` (named after the source image), `documents.jsonl`, `client.jsonl`/`client.json`, `memory.json`, `server.log` and `verdict.json`; `replay` refuses a directory that already holds a run unless `--overwrite`. `--policy` sets every policy switch (`B0`, `B1`, `P`); `--set switch=value` overrides one (e.g. `--set order=fifo` for an ablation, `--set placement=fixed`). `report` computes the metrics of 04-experiments §4.5 from the event log and writes `metrics.json`. MLflow runs in its own environment (`uv run --with mlflow`), since it would change packages Paddle depends on; its store is `results/mlflow.db`.

## 7.2. WSL2 limits

- **No per-process VRAM in NVML.** WSL2 does not report memory per process, so the budget is enforced inside each worker with Paddle's allocator limit (`FLAGS_gpu_memory_limit_mb`) and checked from whole-GPU NVML readings, taken while the worker is the only GPU process.
- **Sysmem fallback.** When the whole GPU is full, the Windows driver silently spills to system RAM instead of failing. Budgets keep the GPU below capacity, so this only matters for runs that fill the GPU; for those, set "CUDA – Sysmem Fallback Policy" to "Prefer No Sysmem Fallback" in the NVIDIA control panel and restart WSL.
- **`make check-budget`** (`BUDGET_GIB=4` by default) first runs `env-check`, then fills a fresh worker's allocator, limited as `serve` limits it (the default profile's context + 64 MiB outside the allocator; `--profile` for another), in 64 MiB chunks: the allocator must refuse within one chunk of its limit, the worker's device memory (NVML, read again after 1 s because WSL2 readings lag) must stay within the budget + 64 MiB, and the GPU below capacity − 512 MiB. It must pass before every budget experiment.
- Other GPU users (e.g. image-generation tools) must be stopped before experiments; `make env-check` reports GPU processes and free memory.

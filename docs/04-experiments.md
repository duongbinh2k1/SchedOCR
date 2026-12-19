# 4. Experiments

## 4.1. Rules

- Same models, precision, GPU, trace, seed and budget across every system in a comparison.
- One run per configuration by default. A comparison whose gap is close to run-to-run noise is repeated (`REPEATS=n`) and reported as mean and min–max.
- Every run goes through the product as a user would: the bench starts a fresh `schedocr serve` with the run's configuration, waits until it is ready (workers and assembly warmed up), and an open-loop client sends each trace job at its time over HTTP, whatever the server is doing. A job's arrival is stamped by the server when its request comes in, so upload time counts against its deadline.
- `make check-budget` passes for every budget before an experiment uses it; each run checks after the fact that its workers stayed within their budgets (+64 MiB each; on WSL2 the device reading is device-wide, so the check is on the sum) and the whole GPU stayed below capacity − 512 MiB (`schedocr_bench/memory_check.py`, `memory.json`).
- A run is reported only if it ended, passed its memory check, and its client offered the trace's load (every job accepted, and the server stamped each job within 50 ms of when the trace says at p99: the arrival lag, from the server's `job_arrived` events against the client's start on the same host clock, `client.json`). The memory check also fails if the device sampler stopped or took fewer than a quarter of its samples (`memory.json`, `sampled`), and a run whose event log is cut short is not reported. `verdict.json` records this for every run that started, including one that broke off (`CRASHED`, run again by the scripts); `schedocr-bench report` leaves the others out and names them with the reason. A stored trace must be byte for byte what the generator makes now, or the script stops.
- Every result directory holds: the event log, the resolved config with the git commit (dirty if any file differs or is new) and the command line, a copy of the profile used (`profile.yaml`), the client's log, the server's log, and `nvidia-smi` before and after. Runs can be logged to MLflow afterwards (`make mlflow-log`).
- A negative result is a result: report it with the same care.

## 4.2. Hypotheses

| ID | Hypothesis | Rejected if |
|---|---|---|
| H1 | Under a fixed budget, the full single-worker planner (EDF + memory-aware batching + lookahead residency + OOM recovery) has a higher on-time rate than all-resident serving (B0) and fixed-batch LRU (B1), with zero failed jobs down to 4 GiB | Differences are within run-to-run noise, or it fails jobs that a baseline completes |
| H2 | With the same total VRAM, two 4 GiB workers sharing every kind beat one 8 GiB worker above one worker's capacity, in on-time rate and throughput | One worker is as good, within noise |

## 4.3. Systems compared

| Name | Description |
|---|---|
| B0 | All models loaded up front and never evicted; tasks in arrival order (FIFO), fixed batches (a batch may span pages). Meant for budgets that hold every model: a model that does not fit beside the others fails the jobs that need it |
| B1 | LRU residency on demand, FIFO, fixed batches |
| P | Full planner, one worker (EDF, memory-aware, lookahead, OOM recovery) |
| P×n shared / fixed | n workers; every kind on all / the autoregressive kinds (formula, table) on one worker, the rest on the others |

## 4.4. Workloads

- **Data:** OmniDocBench v1.6 (1651 pages, ten document sources), pinned dataset revision.
- **Traces:** jobs of 1–46 pages drawn from the dataset (70 % short jobs of 1–2 pages, the rest 20–46 pages), open-loop Poisson arrivals at a given offered load in pages per second, the arrival times scaled so that a trace offers exactly that load (all pages / last arrival; D-17); fixed seed per trace (`schedocr-bench trace`, `schedocr_bench/trace.py`).
- **Mix:** every trace draws from all 1651 pages (mixed). A formula-heavy mix (≥ 3 displayed formulas per page: 222 pages) exists in `schedocr-bench trace --mix formula` but no experiment uses it (D-16).
- **Capacity:** pages/s of P at 4 GiB with every job queued at once (a burst trace), on the mixed mix (E0). Every load below is a multiple of it.

## 4.5. Metrics

| Metric | Definition |
|---|---|
| On-time rate | Jobs finished before deadline / jobs submitted (failed jobs count as late) |
| Goodput | Pages/s of jobs finished on time |
| Throughput | Pages/s finished |
| Latency | Page p50/p95/p99; short-job (≤ 2 pages) p95; long-job seconds per page |
| Memory | Device peak sampled every 20 ms through the run vs. workers × budget, allocator high-water mark per worker (`memory.json`); OOM count (batches and model loads; before load OOMs were reported, one killed its worker, and no E1/E2 run had a worker die); failed jobs |
| Model churn | Loads and evictions per run (`report` shows loads; every metric is in `metrics.json`) |

## 4.6. Experiment list

| ID | Question | Systems | Variable |
|---|---|---|---|
| E0 | Precondition | P | Budget check, smoke run, capacity; every load below is chosen from it |
| E1 | RQ1 | B0, B1, P | Budget 12, 8, 6, 4, 3, 2.5 GiB (12 GiB is about the most a 16 GiB card leaves one worker), mixed trace at 0.8× capacity |
| E2 | RQ1 | P | Ablation at 4 GiB: remove EDF / memory-aware batching / lookahead / OOM recovery one at a time; mixed trace at 0.8× capacity; three repeats |
| E3 | RQ2 | P×1; P×n shared, fixed | Mixed trace at 1.5× one worker's capacity, so one worker cannot keep up: 8 GiB as 1×8 and 2×4 (shared, fixed); then 3×4 fixed |

## 4.7. Running them

One script per experiment, `scripts/e0.sh` … `scripts/e3.sh`, all built on `scripts/lib.sh`:

- run E0 first; it prints the capacity that the others take as an argument;
- traces are made by the script from a fixed seed, so a rerun sees the same input;
- one run of every configuration; `REPEATS=n` runs each n times, repeat by repeat, so drift spreads over all configurations;
- results go to `results/runs/<experiment>/<configuration>_r<k>`, the summary to `results/<experiment>.txt`; a finished run is not run again and a half-done one is cleared, so a stopped script is simply restarted;
- `DRY=1` prints the commands without running anything.

Order: E0 first, then E1 … E3 in any order.

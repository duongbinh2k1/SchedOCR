# 4. Experiments

## 4.1. Rules

- Same models, precision, GPU, trace, seed and budget across every system in a comparison.
- One run per configuration by default. A comparison whose gap is close to run-to-run noise is repeated (`REPEATS=n`) and reported as mean and min–max.
- `make check-budget` passes before every budget experiment; each run checks after the fact that its workers stayed within their budgets (+64 MiB each; on WSL2 the device reading is device-wide, so the check is on the sum) and the whole GPU stayed below capacity − 512 MiB (`bench/memory_check.py`, written to `memory.json`). A run that fails a check is discarded, not reported: `schedocr report` leaves it out and names it. Nodes of a dispatcher run that share a device (emulated on one machine) each see all of them, so they are checked together, on their sum. Workers and assembly processes are warmed up before the clock starts.
- Every result directory holds: the event log, the resolved config with the git commit and the command line, a copy of the profile used (`profile.yaml`), and `nvidia-smi` before and after.
- A negative result is a result: report it with the same care.

## 4.2. Hypotheses

| ID | Hypothesis | Rejected if |
|---|---|---|
| H1 | Under a fixed budget, the full single-worker planner (EDF + memory-aware batching + lookahead residency + OOM recovery) has a higher on-time rate than all-resident serving (B0) and fixed-batch LRU (B1), with zero failed jobs down to 4 GiB | Differences are within run-to-run noise, or it fails jobs that a baseline completes |
| H2 | Automatic placement with N=2 workers matches or beats the best fixed split and the shared configuration on every workload mix, in on-time rate and throughput | A fixed configuration is better on some mix beyond noise |
| H3 | Under overload, deadline-aware admission keeps goodput near capacity while the baselines' goodput falls | Goodput gain disappears once rejected jobs are counted |
| H4 (phase 2) | State-aware routing beats round-robin and least-loaded with 2 and 3 nodes, on mixed workloads | No difference beyond noise |

## 4.3. Systems compared

| Name | Description |
|---|---|
| B0 | All models loaded up front and never evicted; tasks in arrival order (FIFO), fixed batches (a batch may span pages). Meant for budgets that hold every model: a model that does not fit beside the others fails the jobs that need it |
| B1 | LRU residency on demand, FIFO, fixed batches |
| P | Full planner, one worker (EDF, memory-aware, lookahead, OOM recovery) |
| P + admission | P with admission control (C4) |
| P×n shared / fixed / auto | n workers; every kind on all / the autoregressive kinds (formula, table) on one worker, the rest on the others / automatic placement |
| Dispatch RR / LL / state | Phase 2 routing: round-robin / least-loaded / state-aware |

## 4.4. Workloads

- **Data:** OmniDocBench v1.6 (1651 pages, ten document sources), pinned dataset revision.
- **Traces:** jobs of 1–46 pages drawn from the dataset (70 % short jobs of 1–2 pages, the rest 20–46 pages), open-loop Poisson arrivals at a given offered load in pages per second, the arrival times scaled so that a trace offers exactly that load (all pages / last arrival; D-17); fixed seed per trace (`schedocr trace`, `bench/trace.py`).
- **Mix:** every trace draws from all 1651 pages (mixed). A formula-heavy mix (≥ 3 displayed formulas per page: 222 pages) exists in `schedocr trace --mix formula` but no experiment uses it (D-16).
- **Capacity:** pages/s of P at 4 GiB with every job queued at once (a burst trace), on the mixed mix (E0). Every load below is a multiple of it.
- **Load sweep:** arrival rate at 0.5, 1 and 2× measured capacity, for H3.

## 4.5. Metrics

| Metric | Definition |
|---|---|
| On-time rate | Jobs finished before deadline / jobs submitted (rejected and failed count as late) |
| Goodput | Pages/s of jobs finished on time |
| Throughput | Pages/s finished |
| Latency | Page p50/p95/p99; short-job (≤ 2 pages) p95; long-job seconds per page |
| Memory | Device peak sampled every 20 ms through the run vs. workers × budget, allocator high-water mark per worker (`memory.json`); OOM count; failed jobs |
| Model churn | Loads and evictions per run |

## 4.6. Experiment list

| ID | Question | Systems | Variable |
|---|---|---|---|
| E0 | Precondition | P | Budget check, smoke run, capacity; every load below is chosen from it |
| E1 | RQ1 | B0, B1, P | Budget 12, 8, 6, 4, 3, 2.5 GiB (12 GiB is about the most a 16 GiB card leaves one worker), mixed trace at 0.8× capacity |
| E2 | RQ1 | P | Ablation at 4 GiB: remove EDF / memory-aware batching / lookahead / OOM recovery one at a time; mixed trace at 0.8× capacity; three repeats |
| E3 | RQ2 | P×1; P×n shared, fixed, auto | Mixed trace at 1.5× one worker's capacity, so one worker cannot keep up: 8 GiB as 1×8 and 2×4 (shared, fixed, auto); then 12 GiB as 3×4 (fixed, auto), where the fixed split leaves formula and table on one worker and auto may give them several |
| E4 | RQ3 | B1, P, P + admission | Load sweep at 4 GiB: 0.5, 1, 2× capacity |
| E5 | RQ4 | Dispatch RR, LL, state | 1, 2, 3 nodes and a node killed mid-run. On one GPU the nodes are emulated (separate processes over TCP, one 4 GiB worker each, sharing the GPU), so every node count gets the same load and only routing varies; scaling needs rented GPUs |

## 4.7. Running them

One script per experiment, `scripts/e0.sh` … `scripts/e5.sh`, all built on `scripts/lib.sh`:

- run E0 first; it prints the capacity that the others take as an argument;
- traces are made by the script from a fixed seed, so a rerun sees the same input;
- one run of every configuration; `REPEATS=n` runs each n times, repeat by repeat, so drift spreads over all configurations;
- results go to `results/runs/<experiment>/<configuration>_r<k>`, the summary to `results/<experiment>.txt`; a finished run is not run again and a half-done one is cleared, so a stopped script is simply restarted;
- `DRY=1` prints the commands without running anything.

Order: E0 first, then E1 … E5 in any order.

# 4. Experiments

## 4.1. Rules

- Same models, precision, GPU, trace, seed and budget across every system in a comparison.
- At least 3 repeats per configuration; report mean and 95% confidence interval (or min–max for 3 runs).
- `make check-budget` passes before every budget experiment; each run checks after the fact that its workers stayed within their budgets (+64 MiB each; on WSL2 the device reading is device-wide, so the check is on the sum) and the whole GPU stayed below capacity − 512 MiB (`bench/memory_check.py`, written to `memory.json`). A run that fails a check is discarded, not reported: `schedocr report` leaves it out and names it. Workers and assembly processes are warmed up before the clock starts, as the PaddleX baseline is.
- Every result directory holds: the event log, the resolved config, the profile used, the git commit, the command line, and `nvidia-smi` before and after.
- A negative result is a result: report it with the same care.

## 4.2. Hypotheses

| ID | Hypothesis | Rejected if |
|---|---|---|
| H1 | Under a fixed budget, the full single-worker planner (EDF + memory-aware batching + lookahead residency + OOM recovery) has a higher on-time rate than page-by-page serving and fixed-batch LRU, with zero failed jobs down to 4 GiB | Differences are within run-to-run noise, or it fails jobs that a baseline completes |
| H2 | Automatic placement with N=2 workers matches or beats the best fixed split and the shared configuration on every workload mix, in on-time rate and throughput | A fixed configuration is better on some mix beyond noise |
| H3 | Length-aware batching of formula/table reduces p95 formula batch time and raises the on-time rate on formula-heavy workloads | No improvement beyond noise, or prediction error too high to group usefully |
| H4 | Under overload, deadline-aware admission keeps goodput near capacity while the baselines' goodput falls | Goodput gain disappears once rejected jobs are counted |
| H5 | The planner beats the industrial baseline (Triton dynamic batching / PaddleX serving) on on-time rate at equal budget | Industrial baseline is as good |
| H6 (phase 2) | State-aware routing beats round-robin and least-loaded at 2 and 4 GPUs, on mixed workloads | No difference beyond noise |

## 4.3. Systems compared

| Name | Description |
|---|---|
| B0 | All models loaded up front and never evicted; tasks in arrival order (FIFO), fixed batches (a batch may span pages). Meant for budgets that hold every model: a model that does not fit beside the others fails the jobs that need it |
| B2 | LRU residency on demand, FIFO, fixed batches |
| P | Full planner, one worker (EDF, memory-aware, lookahead, OOM recovery) |
| P + length | P with length-aware batching (C4) |
| P + admission | P with admission control (C5) |
| P×2 shared / fixed / auto | Two workers; every kind on both / formula vs. the rest / automatic placement |
| Industrial | Triton Inference Server (Paddle backend, dynamic batching) or PaddleX serving, same models, same pipeline logic outside the server; one of the two, decided at implementation |
| Dispatch RR / LL / state | Phase 2 routing: round-robin / least-loaded / state-aware |

## 4.4. Workloads

- **Data:** OmniDocBench v1.6 (1651 pages, nine document sources), pinned dataset revision.
- **Traces:** jobs of 1–46 pages drawn from the dataset (70 % short jobs of 1–2 pages, the rest 20–46 pages), open-loop Poisson arrivals at a given offered load in pages per second; fixed seed per trace (`schedocr trace`, `bench/trace.py`). Quality runs use every page of the set once, as one-page jobs.
- **Mixes:** text-only (pages without formulas or tables: 908 pages), formula-heavy (≥ 3 displayed formulas per page: 222 pages), mixed (all 1651 pages), classified from OmniDocBench's layout annotations.
- **Load sweep:** arrival rate from 0.25× to 2× measured capacity, for H4 and for capacity curves.
- **Full-dataset run:** all 1651 pages, for quality scoring and long-run stability.

## 4.5. Metrics

| Metric | Definition |
|---|---|
| On-time rate | Jobs finished before deadline / jobs submitted (rejected and failed count as late) |
| Goodput | Pages/s of jobs finished on time |
| Throughput | Pages/s finished |
| Latency | Page p50/p95/p99; short-job (≤ 2 pages) p95; long-job seconds per page |
| Memory | Device peak sampled every 20 ms through the run vs. workers × budget, allocator high-water mark per worker (`memory.json`); OOM count; failed jobs |
| Model churn | Loads and evictions per run; placement changes |
| Quality | OmniDocBench Overall (text edit distance, formula CDM, table TEDS), formula and reading-order edit distance (`schedocr score`); must match the reference PP-StructureV3 pipeline (`schedocr reference`): Overall within 1 point, no headline metric clearly worse (D-11) |

## 4.6. Experiment list

| ID | Question | Systems | Variable |
|---|---|---|---|
| E1 | RQ1 | B0, B2, P | Budget 16 → 2.5 GiB, mixed trace |
| E2 | RQ1 | P | Ablation: remove EDF / memory-aware batching / lookahead / OOM recovery one at a time |
| E3 | RQ2 | P×1; P×n shared, fixed, auto | Mixed and formula-heavy traces at a load one worker can nearly serve (~0.08–0.1 pages/s): 8 GiB as 1×8 and 2×4; then a worker-count sweep at 12 GiB total (1×12, 2×6, 3×4, 4×3), where the fixed split leaves formula on one worker and auto may give it several |
| E4 | RQ3 | P, P + length | Formula-heavy and mixed traces |
| E5 | RQ4 | B2, P, P + admission | Load sweep |
| E6 | H5 | Industrial, P | Mixed trace, equal budget, load sweep |
| E7 | Quality | P vs. reference pipeline | Full dataset |
| E8 | RQ5 | Dispatch RR, LL, state | 1, 2, 4 rented GPUs; node failure demo |
| E9 | C7 | P with a swapped model | Replace one model (another formula model, or text detection on a second runtime) with only an adapter and a profile; show ordering, batch sizes and placement adapt with no planner change, and report the new model's effect on time and quality |

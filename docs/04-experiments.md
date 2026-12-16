# 4. Experiments

## 4.1. Rules

- Same models, precision, GPU, trace, seed and budget across every system in a comparison.
- At least 3 repeats per configuration; report mean and 95% confidence interval (or min–max for 3 runs).
- `make check-budget` passes before every budget experiment; each run checks after the fact that its workers stayed within their budgets (+64 MiB each; on WSL2 the device reading is device-wide, so the check is on the sum) and the whole GPU stayed below capacity − 512 MiB (`bench/memory_check.py`, written to `memory.json`). A run that fails a check is discarded, not reported: `schedocr report` leaves it out and names it. Workers and assembly processes are warmed up before the clock starts, as the PaddleX baseline is.
- Every result directory holds: the event log, the resolved config with the git commit and the command line, a copy of the profile used (`profile.yaml`), and `nvidia-smi` before and after.
- A negative result is a result: report it with the same care.

## 4.2. Hypotheses

| ID | Hypothesis | Rejected if |
|---|---|---|
| H1 | Under a fixed budget, the full single-worker planner (EDF + memory-aware batching + lookahead residency + OOM recovery) has a higher on-time rate than all-resident serving (B0) and fixed-batch LRU (B1), with zero failed jobs down to 4 GiB | Differences are within run-to-run noise, or it fails jobs that a baseline completes |
| H2 | Automatic placement with N=2 workers matches or beats the best fixed split and the shared configuration on every workload mix, in on-time rate and throughput | A fixed configuration is better on some mix beyond noise |
| H3 | Length-aware batching of formula/table reduces p95 formula batch time and raises the on-time rate on formula-heavy workloads | No improvement beyond noise, or prediction error too high to group usefully |
| H4 | Under overload, deadline-aware admission keeps goodput near capacity while the baselines' goodput falls | Goodput gain disappears once rejected jobs are counted |
| H5 | The planner beats the industrial baseline (PaddleX serving behaviour, D-12) on on-time rate at equal budget | Industrial baseline is as good |
| H6 (phase 2) | State-aware routing beats round-robin and least-loaded at 2 and 4 GPUs, on mixed workloads | No difference beyond noise |

## 4.3. Systems compared

| Name | Description |
|---|---|
| B0 | All models loaded up front and never evicted; tasks in arrival order (FIFO), fixed batches (a batch may span pages). Meant for budgets that hold every model: a model that does not fit beside the others fails the jobs that need it |
| B1 | LRU residency on demand, FIFO, fixed batches |
| P | Full planner, one worker (EDF, memory-aware, lookahead, OOM recovery) |
| P + length | P with length-aware batching (C4) |
| P + admission | P with admission control (C5) |
| P×2 shared / fixed / auto | Two workers; every kind on both / formula vs. the rest / automatic placement |
| Industrial | PaddleX serving behaviour (D-12): one `PPStructureV3` instance, jobs first come first served, pages one after another, same models and VRAM budget, warmed up before the clock starts |
| Dispatch RR / LL / state | Phase 2 routing: round-robin / least-loaded / state-aware |

## 4.4. Workloads

- **Data:** OmniDocBench v1.6 (1651 pages, nine document sources), pinned dataset revision.
- **Traces:** jobs of 1–46 pages drawn from the dataset (70 % short jobs of 1–2 pages, the rest 20–46 pages), open-loop Poisson arrivals at a given offered load in pages per second; fixed seed per trace (`schedocr trace`, `bench/trace.py`). Quality runs use every page of the set once, as one-page jobs.
- **Mixes:** text-only (pages without formulas or tables: 908 pages), formula-heavy (≥ 3 displayed formulas per page: 222 pages), mixed (all 1651 pages), classified from OmniDocBench's layout annotations.
- **Capacity:** pages/s of P with every job queued at once (a burst trace), per mix and budget (E0). Every load below is a multiple of it.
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
| E0 | Precondition | P | Budget check, smoke run, capacity per mix; every load below is chosen from it |
| E1 | RQ1 | B0, B1, P | Budget 12, 8, 6, 4, 3, 2.5 GiB (12 GiB is about the most a 16 GiB card leaves one worker), mixed trace at 0.8× capacity |
| E2 | RQ1 | P | Ablation at 4 GiB: remove EDF / memory-aware batching / lookahead / OOM recovery one at a time |
| E3 | RQ2 | P×1; P×n shared, fixed, auto | Mixed and formula-heavy traces at a load one worker can nearly serve (~0.08–0.1 pages/s): 8 GiB as 1×8 and 2×4; then a worker-count sweep at 12 GiB total (1×12, 2×6, 3×4, 4×3), where the fixed split leaves formula on one worker and auto may give it several |
| E4 | RQ3 | P, P + length | Formula-heavy and mixed traces at 0.8× capacity; the length model is first fitted from the formulas E1 and E3's P runs logged |
| E5 | RQ4 | B1, P, P + admission | Load sweep at 4 GiB: 0.25, 0.5, 1, 1.5, 2× capacity |
| E6 | H5 | Industrial, P | Mixed trace, 8 GiB each, 0.5, 1, 1.5× capacity |
| E7 | Quality | B0, P vs. reference pipeline | Full dataset, scored with CDM; one run each (output does not depend on timing) |
| E8 | RQ5 | Dispatch RR, LL, state | 1, 2, 4 nodes and a node killed mid-run. On one GPU the nodes are emulated (separate processes over TCP, one 3 GiB worker each, sharing the GPU), so every node count gets the same load and only routing varies; scaling needs rented GPUs |
| E9 | C7 | P with a swapped model | Replace one model (another formula model, or text detection on a second runtime) with only an adapter and a profile; show ordering, batch sizes and placement adapt with no planner change, and report the new model's effect on time and quality |

## 4.7. Running them

One script per experiment, `scripts/e0.sh` … `scripts/e8.sh` (E9 has none yet), all built on `scripts/lib.sh`:

- run E0 first; it prints the capacity per mix that the others take as arguments (each script's header says which);
- traces are made by the script from a fixed seed, so a rerun sees the same input;
- `REPEATS` runs (default 3) of every configuration, repeat by repeat, so drift spreads over all configurations;
- results go to `results/runs/<experiment>/<configuration>_r<k>`, the summary to `results/<experiment>.txt`; a finished run is not run again and a half-done one is cleared, so a stopped script is simply restarted;
- `DRY=1` prints the commands without running anything.

Order: E0, E1, E2, E3, then E4 (needs E1 and E3), E5, E6, E7, E8.

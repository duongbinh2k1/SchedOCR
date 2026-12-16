# 5. Plan

Eight months from mid-December 2026. Months 1–4 deliver a complete thesis on their own; phase 2 adds to it and must not put it at risk.

## 5.1. Roadmap

| Month | Work | Gate (must hold to move on) |
|---|---|---|
| 1 | Skeleton: package layout, config, event log, worker process with budget enforcement, profiling tool, single-worker planner with FIFO + fixed batches (B0, B2) | B0 parses OmniDocBench pages with reference quality; `check-budget` passes |
| 2 | EDF, memory-aware batching, lookahead residency, OOM recovery, multi-worker with automatic placement; trace replay and metrics | E1 and E3 run end to end with repeats; no failed jobs at 4 GiB |
| 3 | Output-length prediction and length-aware batching; admission control; load sweep tooling; a second adapter or runtime for E9 | E4, E5, E9 run end to end |
| 4 | Industrial baseline; all single-node experiments with repeats; quality run; figures | All single-node results final; draft of the thesis chapters on the single node |
| 5 | Dispatcher, node state reports, routing policies; several nodes emulated on one machine for development | Routing works end to end on emulated nodes |
| 6 | Rented GPUs: E8 at 1, 2, 4 GPUs; failure demo | Results with repeats |
| 7 | Writing; remaining fixes | Full thesis draft |
| 8 | Buffer, review, defense preparation | |

If month 4 slips, phase 2 shrinks (2 GPUs only, no failure demo) before anything in months 1–4 is cut.

## 5.2. Checklist (month 1)

- [x] `pyproject.toml`, Makefile, ruff, mypy, pytest
- [x] pre-commit hooks
- [x] Import-rule test for the pure packages
- [x] Core types: units, ids, task kinds, model keys, jobs, pages, tasks, deadlines
- [x] Config loading: model catalog, profiles
- [x] Event log writer and reader
- [x] Interfaces: task contracts, `ModelAdapter`, `Runtime`, `Workflow`, registry
- [x] PP-StructureV3 workflow (task expansion)
- [x] Paddle runtime (allocator limit, memory stats) and PP-StructureV3 adapters; model catalog
- [x] Contract checks and GPU tests for adapters
- [x] Contract tests pass on the GPU (5 adapters; OOM recovery on formula at 2 GiB)
- [x] Worker logic: load / evict / run, page images, crops, OOM reporting (GPU test: reads the text of a page)
- [x] Worker process loop (with the transport)
- [x] `check-budget` and `env-check` (allocator refuses at its limit; worker stays within budget)
- [x] Profiling tool: batch × input-size sweep → profile YAML (`schedocr profile`)
- [x] Planner skeleton: job/page/task state, page DAG, FIFO order, fixed batches, `all` / `lru` residency (B0, B2), multi-worker ready, dead-worker requeue
- [x] Node loop and ZeroMQ transport (GPU test: 3 OmniDocBench pages end to end on a 4 GiB worker; dead workers detected, work requeued)
- [x] Render and assembly pools (PDF and images; PaddleX assembly in CPU processes, extra recognitions scheduled as page tasks; GPU test: 5 pages to Markdown)
- [x] Trace generator and replay CLI (`schedocr trace`, `schedocr replay`; workers warm up before the run clock starts)
- [x] OmniDocBench scoring in a separate venv (`schedocr score`, `schedocr reference`; B0 matches the reference on 100 pages, D-11)

## 5.3. Checklist (month 2)

- [x] Run metrics from the event log (`schedocr report`)
- [x] EDF ordering, resident model preferred within one load time
- [x] Memory-aware batching: similar mates from a window, activation estimate within the free budget
- [x] Lookahead residency (next use from queues and learned kind edges)
- [x] OOM recovery: cap with ceiling, learned activation scale, input floors, one retry at full room
- [x] E1 first pass: B0, B2, P across budgets on a mixed trace (on time at 4 GiB: B2 0.35, P 0.70; at 3 GiB: B2 fails every job, P 0.45; device memory slightly over budget, so re-run under D-14)
- [ ] E1 under D-14, then repeats
- [x] Multi-worker placement: shared, fixed split, automatic (C3)
- [x] Admission control: `late` and `horizon` variants (C5)
- [x] Output-length prediction: hints, model, fitting, length-aware batching (C4)
- [ ] Fit the formula length model on real runs; P vs P+length
- [ ] Repeats and E3
- [x] Industrial baseline: PaddleX serving behaviour (C8, D-12)
- [ ] E6 runs
- [x] Dispatcher core: node reports, routing rr/ll/state, node down and re-routing (C6)
- [x] Dispatcher transport (ZeroMQ), node intake, emulated nodes, failure demo script
- [ ] Emulated-node runs on the GPU
- [x] Failure handling per 02-architecture §2.5: dead workers restarted (at most 3 times), their kinds covered meanwhile; a crashed batch retried once, alone, then its job fails; stall detection; children exit with their node
- [x] Measurement: device memory sampled through the run, allocator high-water mark per worker, post-run memory check (`memory.json`; `report` leaves failing runs out), assembly warm-up, commit and command line in `config.json`
- [x] Dispatcher: node reports decide where a job is (no double assign), endings acknowledged, late re-routed jobs keep their deadline, `dispatch --resume`

## 5.4. Designed but not done

Kept here so that none of it is mistaken for done.

- HTTP intake for clients (02-architecture §2.2; the node serves a trace or a dispatcher only).
- Output length, Use 2: predicted output length in the run-time estimate (03-design §3.8).
- Deployment scripts for rented GPUs (E2 on real nodes; emulated nodes on one GPU work).
- A tool aggregating repeats (mean and 95 % CI, 04-experiments §4.1); `report` shows runs one by one.
- E9 (a swapped model) and its adapter.
- A dispatcher restart is tested on the dispatcher logic and the node link, not end to end with real processes.

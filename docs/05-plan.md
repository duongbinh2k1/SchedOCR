# 5. Plan

Eight months from mid-December 2026. Months 1–4 deliver a complete thesis on their own; phase 2 adds to it and must not put it at risk.

## 5.1. Roadmap

| Month | Work | Gate (must hold to move on) |
|---|---|---|
| 1 | Skeleton: package layout, config, event log, worker process with budget enforcement, profiling tool, single-worker planner with FIFO + fixed batches (B0, B1) | B0 parses OmniDocBench pages with reference quality; `check-budget` passes |
| 2 | EDF, memory-aware batching, lookahead residency, OOM recovery, multi-worker with automatic placement; trace replay and metrics | E1 and E3 run end to end; no failed jobs at 4 GiB |
| 3 | Admission control; load sweep tooling | E4 runs end to end |
| 4 | All single-node experiments; figures | All single-node results final; draft of the thesis chapters on the single node |
| 5 | Dispatcher, node state reports, routing policies; several nodes emulated on one machine for development | Routing works end to end on emulated nodes |
| 6 | Rented GPUs: E5 on real nodes; failure demo | Results on real nodes |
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
- [x] Planner skeleton: job/page/task state, page DAG, FIFO order, fixed batches, `all` / `lru` residency (B0, B1), multi-worker ready, dead-worker requeue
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
- [x] Experiment scripts `e0.sh`–`e5.sh` on `lib.sh` (04-experiments §4.7)
- [x] E0, E1 (one run per configuration, a second at 12 GiB; D-15)
- [x] Multi-worker placement: shared, fixed split, automatic (C3)
- [x] Admission control: `late` and `horizon` variants (C5)
- [x] Output-length prediction: hints, model, fitting, length-aware batching (C4)
- [ ] E2, E3, E4
- [x] Industrial baseline: PaddleX serving behaviour (C8, D-12)
- [x] Dispatcher core: node reports, routing rr/ll/state, node down and re-routing (C6)
- [x] Dispatcher transport (ZeroMQ), node intake, emulated nodes, failure demo script
- [ ] E5: emulated-node runs on the GPU
- [x] Failure handling per 02-architecture §2.5: dead workers restarted (at most 3 times), their kinds covered meanwhile; a crashed batch retried once, alone, then its job fails; stall detection; children exit with their node
- [x] Measurement: device memory sampled through the run, allocator high-water mark per worker, post-run memory check (`memory.json`; `report` leaves failing runs out), assembly warm-up, commit and command line in `config.json`
- [x] Dispatcher: node reports decide where a job is (no double assign), endings acknowledged, late re-routed jobs keep their deadline, `dispatch --resume`

## 5.4. Designed but not done

Kept here so that none of it is mistaken for done.

- HTTP intake for clients (02-architecture §2.2; the node serves a trace or a dispatcher only).
- Output length, Use 2: predicted output length in the run-time estimate (03-design §3.8).
- Deployment scripts for rented GPUs (emulated nodes on one GPU work).
- Output-length prediction and length-aware batching (C4) are built and unit-tested but not evaluated: no P vs P+length experiment (D-15).
- A tool aggregating repeats (04-experiments §4.1); `report` shows runs one by one.
- The industrial baseline (PaddleX serving, D-12) is built but not run against P; the quality of P's output is checked only through B0 against the reference on 100 pages (D-11), not for P (D-15).
- A swapped model (another formula model or a second runtime) showing the planner adapts with only an adapter and a profile (C7; D-15).
- A dispatcher restart is tested on the dispatcher logic and the node link, not end to end with real processes.

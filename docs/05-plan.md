# 5. Plan

Eight months from mid-December 2026, one GPU (several GPUs dropped, D-20).

## 5.1. Roadmap

| Month | Work | Gate (must hold to move on) |
|---|---|---|
| 1 | Skeleton: package layout, config, event log, worker process with budget enforcement, profiling tool, single-worker planner with FIFO + fixed batches (B0, B1) | B0 parses OmniDocBench pages with reference quality; `check-budget` passes |
| 2 | EDF, memory-aware batching, lookahead residency, OOM recovery, several workers with shared or fixed placement; trace replay and metrics | E1 and E3 run end to end; no failed jobs at 4 GiB |
| 3–4 | All experiments; figures | All results final; draft of the report's chapters |
| 5–6 | Writing; remaining fixes | Full draft of the report |
| 7–8 | Buffer, review, defense preparation | |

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
- [x] Trace generator and replay CLI (now `schedocr-bench trace`, `schedocr-bench replay`; workers warm up before the run clock starts)
- [x] OmniDocBench scoring against the reference pipeline: B0 matched it on 100 pages (D-11); the scorer was removed later (D-15)

## 5.3. Checklist (month 2)

- [x] Run metrics from the event log (now `schedocr-bench report`)
- [x] EDF ordering, resident model preferred within one load time
- [x] Memory-aware batching: similar mates from a window, activation estimate within the free budget
- [x] Lookahead residency (next use from queues and learned kind edges)
- [x] OOM recovery: cap with ceiling, learned activation scale, input floors, one retry at full room
- [x] Experiment scripts `e0.sh`–`e3.sh` on `lib.sh` (04-experiments §4.7)
- [x] E0
- [x] E1 (rerun on an exact-load trace, D-17)
- [x] Multi-worker placement: shared, fixed split (C3; automatic placement removed, D-19)
- [x] E2 (three repeats, D-16), E3
- [x] Failure handling per 02-architecture §2.5: dead workers restarted (at most 3 times), their kinds covered meanwhile; a crashed batch retried once, alone, then its job fails; stall detection; children exit with their node
- [x] Measurement: device memory sampled through the run, allocator high-water mark per worker, post-run memory check (`memory.json`; `report` leaves failing runs out), assembly warm-up, commit and command line in `config.json`

## 5.4. Restructure: product and bench apart (D-22)

The code as it is laid out now is in 02-architecture §2.7. The steps:

- [x] A. Clean in place: dead code, error types, dependencies, logging (script traps and provenance go with D, test helpers with B)
- [x] B. Planner split (job book, coverage), explicit SLO, per-worker overhead in `WorkerSpec`
- [x] C. Job sources and sinks in the node loop, `node/build.py`, `schedocr_bench` package, `parse`
- [x] D. `serve` (deadline stamped on receipt), bench client and harness (one server per run), in-process replay removed after a parity check
- [x] E. Prometheus sink and Grafana dashboard; MLflow logging of runs
- [x] F. Docs; GPU tests; a short parity run against the old numbers (D-23)
- [x] G. Monitoring that keeps its history: Loki and Alloy for the logs, Prometheus alert rules, the dashboard by bottleneck (07-environment §7.3)
- [x] H. Profile again with the current tool; E0–E3 rerun, E2 also at 3 GiB (D-24, D-25, D-26)
- [x] I. Web interface on the HTTP API (D-29)
- [x] J. What had grown by addition made whole: one way to make a run, one helper for child processes, one table of time limits, one use per job id, blocks with a role (D-31, D-32)
- [x] K. E1 on two more traces, against a rule written before the runs (D-27)

## 5.5. Designed but not done

Kept here so that none of it is mistaken for done.

- Formula quality by CDM (rendered formulas): only edit distance was scored (04 §4.8, D-28).
- Fixed batches without the recovery policy, all else as P: the E2 cell mixes the two effects (04 §4.8).
- A bound on the work the preference for a resident model may put first (03-design §3.15). It would remove the two limits that matter most in use, and it changes every P run of E1–E3.
- More than one trace in E2 and E3, and more than one run per cell in E1. E1 has three traces, at two of its budgets (D-27).
- The stock pipeline as a baseline: B0 and B1 already batch across pages.
- Recovery from a dead worker under load: covered by tests only, no worker died in an experiment.
- No comparison with an industrial serving system (PaddleX serving, D-12, removed in D-15).
- A swapped model (another formula model or a second runtime) showing the planner adapts with only an adapter and a profile (C4; D-15).

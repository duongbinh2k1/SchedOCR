# 5. Plan

Eight months from mid-December 2026, one GPU.

## 5.1. Roadmap

| Month | Work | Gate (must hold to move on) |
|---|---|---|
| 1 | Skeleton: package layout, config, event log, worker process with budget enforcement, profiling tool, planner with FIFO + fixed batches (B0, B1) | B0 parses OmniDocBench pages with reference quality; `check-budget` passes |
| 2 | EDF, memory-aware batching, lookahead residency, OOM recovery, several workers with shared or fixed placement; trace replay and metrics | E1 and E3 run end to end; no failed jobs at 4 GiB |
| 3–4 | All experiments; figures | All results final; draft of the report's chapters |
| 5–6 | Writing; remaining fixes | Full draft of the report |
| 7–8 | Buffer, review, defense preparation | |

## 5.2. Checklist (month 1)

- [x] Tooling: `pyproject.toml`, Makefile, ruff, mypy, pytest, pre-commit hooks, import-rule test
- [x] Core types, config loading, event log
- [x] Interfaces: task contracts, `ModelAdapter`, `Runtime`, `Workflow`, registry
- [x] Paddle runtime, the 5 PP-StructureV3 adapters and the workflow; contract tests pass on the GPU
- [x] Worker process, node loop and ZeroMQ transport
- [x] `check-budget`, `env-check`, profiling tool (`schedocr profile`)
- [x] Planner with FIFO order, fixed batches, `all` / `lru` residency
- [x] Page rendering and assembly in CPU processes
- [x] Trace generator and replay
- [x] OmniDocBench scoring: B0 matched the reference pipeline on 100 pages (D-11); the scorer was removed later (D-15)

## 5.3. Checklist (month 2)

- [x] EDF ordering, memory-aware batching, lookahead residency, OOM recovery
- [x] Several workers: shared, fixed split (automatic placement removed, D-19)
- [x] Failure handling (02-architecture §2.5)
- [x] Run metrics, memory check, experiment scripts (04-experiments §4.7)
- [x] E0; E1 (rerun on an exact-load trace, D-17); E2 (three repeats, D-16); E3

## 5.4. Restructure: product and bench apart (D-22)

- [x] Planner split (job book, coverage), job sources and sinks, `schedocr_bench` package, `parse`
- [x] `serve`, bench client with one server per run; in-process replay removed (D-23)
- [x] Prometheus, Grafana, Loki, alert rules; MLflow logging of runs (07-environment §7.3)
- [x] New profile; E0–E3 rerun, E2 also at 3 GiB (D-24, D-25, D-26)
- [x] Web interface on the HTTP API (D-29)
- [x] One mechanism each for runs, child processes, time limits, job ids and block roles (D-31, D-32)
- [x] E1 on two more traces, against a rule written before the runs (D-27)

## 5.5. Designed but not done

- Formula quality by CDM (rendered formulas): only edit distance was scored (D-28).
- Fixed batches without the recovery policy, all else as P: the E2 cell mixes the two effects (04-experiments §4.8).
- A bound on the work the preference for a resident model may put first (03-design §3.15). It would remove the two limits that matter most in use, and it changes every P run of E1–E3.
- Jobs already late giving way to jobs that can still be on time: three of the nine late short jobs of P at 8 GiB waited for a late long one (04-experiments §4.8). It also changes every P run.
- More than one trace in E2 and E3, and more than one run per cell in E1. E1 has three traces, at two of its budgets (D-27).
- The stock pipeline as a baseline: B0 and B1 already batch across pages.
- Recovery from a dead worker under load: covered by tests only, no worker died in an experiment.
- A comparison with an industrial serving system (PaddleX serving, D-12, removed in D-15).
- A swapped model (another formula model or a second runtime), to show that the planner adapts with only an adapter and a profile (C4; D-15).

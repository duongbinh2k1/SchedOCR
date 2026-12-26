# SchedOCR – notes for AI assistants

M2 internship project: a document-parsing system for one GPU (web interface, HTTP API) built on a deadline-aware scheduler and VRAM manager for a multi-model pipeline (PaddleOCR PP-StructureV3). Several GPUs were dropped (D-20). The aim is a working system measured correctly, not a publication.

Keep to the scope in `docs/01-scope.md`; do not add what §1.5 there rules out (simulator, model tiers); policies are switches of one planner, not separate systems (D-01).

## Where to look

- `docs/README.md` – index and glossary.
- `docs/01-scope.md` – problem, goal, questions, what was built, what is out of scope.
- `docs/02-architecture.md` – processes, data flow, VRAM budgets, failure handling, code layout.
- `docs/03-design.md` – planner algorithms, worker protocol, events.
- `docs/04-experiments.md` – hypotheses, baselines, workloads, metrics, protocol.
- `docs/05-plan.md` – roadmap and checklist.
- `docs/06-conventions.md` – code and documentation conventions.
- `docs/07-environment.md` – machine, commands, the bench, monitoring.
- `src/schedocr/server/web/` – the web interface: plain files, no build step (D-29).
- `docs/08-decisions.md` – decision log; add an entry for every significant decision.

## Rules

- Everything is written in English: docs, code, comments, commit messages.
- The planner (`src/schedocr/planner/`) is pure logic: it must not import Paddle, touch the GPU, do I/O or read the clock. It is driven by events and returns commands (sans-I/O). A test enforces the import rule.
- Internal units: time is `int` nanoseconds, memory is `int` bytes; GiB is base 1024. Convert only at the edges (config, CLI, reports).
- One worker process = one VRAM budget, enforced by Paddle's allocator limit (`FLAGS_gpu_memory_limit_mb`, see `docs/07-environment.md`). On WSL2 NVML cannot report per-process VRAM, so `make check-budget` must pass before every experiment that depends on a budget.
- Do not install PyTorch in the same venv as Paddle.
- Every reported number comes from this repository's code, with the exact command, commit and config recorded next to the result; repeat a run when a gap is near run-to-run noise (D-15).
- When a design changes, update `docs/03-design.md` in place; when a decision is made, add it to `docs/08-decisions.md`.
- Keep the scope narrow: features outside `docs/01-scope.md` need a decision entry first.

## Commands

`make setup`, `make setup-paddle`, `make lint`, `make typecheck`, `make test`, `make test-slow`, `make test-gpu`, `make env-check`, `make check-budget`, `make monitoring`, `make mlflow-log`; experiments: `scripts/e0.sh` … `scripts/e3.sh`, `scripts/e1_traces.sh` (04-experiments §4.7).

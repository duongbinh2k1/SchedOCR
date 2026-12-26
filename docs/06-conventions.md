# 6. Conventions

## 6.1. Language

English everywhere: docs, code, comments, commit messages, event names.

## 6.2. Code

- Python 3.11–3.12, type hints everywhere; `mypy --strict` on `src/`.
- `ruff` for lint and format, line length 100. `make setup` installs pre-commit hooks that run ruff, ruff format and mypy. `make lint` and `make typecheck` cover `src`, `tests` and `scripts`.
- Dataclasses with `slots=True` for state; frozen where possible.
- The planner is pure: no imports of Paddle, ZeroMQ, `time`, `os`, and no file I/O (enforced by a test). Randomness, if any, comes from a seeded generator passed in.
- Comments explain *why*; names explain *what*.

## 6.3. Units

- Time: `int` nanoseconds internally (`now_ns`, `*_ns`); seconds only in config, CLI and reports.
- Memory: `int` bytes internally (`*_bytes`); GiB = 1024³ in config and reports.
- Suffix every quantity with its unit when it is not nanoseconds or bytes.

## 6.4. Logging and events

- Standard `logging` for humans, configured once in each entry point. The JSONL event log is the source of truth for metrics.
- Never log a metric that can be recomputed from events. The exception is a job's and a page's latency and a job's on-time flag on `job_done` / `page_done`, for the live metrics.

## 6.5. Tests

- Unit tests for every planner rule, using a fake clock and fake profiles.
- Trace-replay tests: a small trace through the node loop with fake workers ends with every job done.
- Integration tests with a real worker are marked `gpu` and deselected by default.

## 6.6. Git

- Branch from `main`; small commits with messages `type: summary` (`feat`, `fix`, `docs`, `test`, `refactor`, `exp`).
- Never commit models, datasets, results or secrets. The decision log and the report refer to results by directory name and commit.

## 6.7. Documentation

- Change a design: edit `docs/03-design.md` in place.
- Make a decision: add an entry to `docs/08-decisions.md` (context, decision, consequences).

## 6.8. Environment and experiments

- Never install PyTorch in the same venv as Paddle.
- `make check-budget` must pass before any experiment that depends on a budget.

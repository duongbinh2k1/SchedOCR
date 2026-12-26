# SchedOCR documentation

| File | Contents | Read when |
|---|---|---|
| [01-scope.md](01-scope.md) | Problem, goal, questions, what was built, out of scope | You want to know *why* |
| [02-architecture.md](02-architecture.md) | Processes, data flow, VRAM budgets, failure handling, code layout | Before reading code |
| [03-design.md](03-design.md) | Planner algorithms, worker protocol, adding a model or a pipeline, events, known limits | Writing or changing a module |
| [04-experiments.md](04-experiments.md) | Hypotheses, baselines, workloads, metrics, protocol | Before running an experiment |
| [05-plan.md](05-plan.md) | Roadmap, milestones, checklist | Start of each week |
| [06-conventions.md](06-conventions.md) | Code, units, logging, testing, git | Before committing |
| [07-environment.md](07-environment.md) | Setting up a machine, WSL2 notes; commands, the bench, monitoring | Setting up a machine |
| [08-decisions.md](08-decisions.md) | Decision log | Changing direction |
| [09-related-work.md](09-related-work.md) | What others did, and where this project stands | Writing, or asking "is this new?" |

## Glossary

| Term | Meaning |
|---|---|
| Job | A document submitted by a client: one or more pages, one deadline |
| Page | One page image; the unit that flows through the pipeline |
| Task kind | `layout`, `text_det`, `text_rec`, `table`, `formula`; each served by one model |
| Task | One input for one model: a page for layout and det, a region or text line for the others |
| Batch | Several tasks of the same kind in one model call |
| Head kinds | `layout`, then `text_det` (formulas painted white): every page runs them first |
| Autoregressive kind | A kind served by a decoder whose batch time grows with its longest output (formula, table) |
| Task contract | The typed input and output of a task kind, independent of any model |
| Adapter | Wraps one model behind its kind's contract; declares max batch, resize rule, autoregressive |
| Runtime | The inference engine of a worker (Paddle first); enforces the worker's VRAM budget |
| Workflow | The page DAG: which tasks a page starts with and which children each output creates |
| Residency | A model is loaded on a worker and ready to run |
| Budget | The VRAM a worker may use: CUDA context + 64 MiB of growth outside the allocator + the runtime's memory limit (Paddle: allocator limit; D-14) |
| Worker | A process that owns one VRAM budget on one GPU and runs model batches |
| Placement | Which task kinds each worker runs |
| Node | One GPU with its planner and its workers |
| SLO | Per-job deadline: arrival + 10 s + 5 s × pages |
| On-time rate | Fraction of jobs finished before their deadline |
| Goodput | Pages per second that belong to jobs finished on time |

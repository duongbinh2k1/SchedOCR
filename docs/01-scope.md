# 1. Scope

## 1.1. Problem

Modern document parsing is a pipeline of several deep models. PP-StructureV3 runs, per page:

1. layout detection (PP-DocLayout_plus-L) on the page;
2. text detection (PP-OCRv5_server_det) on the page;
3. text recognition (PP-OCRv5_server_rec) on every detected line;
4. table recognition (SLANet_plus) on every table region;
5. formula recognition (PP-FormulaNet_plus-L) on every formula region.

Serving such a pipeline to many clients on limited GPUs raises problems that a single-model server does not have:

- **Work per page is unknown until layout runs.** A page may hold no formulas or thirty; the stages after layout fan out by content.
- **Costs differ by orders of magnitude.** On an RTX 5060 Ti a layout batch takes a few tens of milliseconds; a formula batch takes about a second and, in the worst case, tens of seconds, because the formula decoder is autoregressive and one long formula holds the whole batch.
- **VRAM is shared by weights and activations.** Keeping every model loaded leaves little room for large batches; loading on demand costs seconds per switch.
- **Documents differ in length.** A 46-page report processed page by page blocks a 1-page receipt that arrived later.
- **Out-of-memory errors are input-dependent.** The same batch size that fits one page fails on a large one.

## 1.2. Goal

Build a serving system that keeps per-job deadlines under load, within a fixed VRAM budget, without OOM failures, and measure it correctly against simple and industrial baselines.

## 1.3. Research questions

- **RQ1 (single worker).** Within a fixed VRAM budget, how much do deadline ordering, memory-aware batching and budgeted model residency improve the on-time rate and throughput over page-by-page serving? How low can the budget go?
- **RQ2 (several workers, one GPU).** Can the planner decide which worker runs which model from measured load, and match or beat every hand-made split on every workload mix?
- **RQ3 (output length).** Does predicting the output length of autoregressive models (formula, table) and batching inputs of similar length shorten batches and improve deadlines?
- **RQ4 (overload).** When arrivals exceed capacity, does deadline-aware admission keep goodput up where the baselines collapse?
- **RQ5 (several GPUs, phase 2).** Does routing jobs by node state (resident models, free VRAM, queued deadlines) beat round-robin and least-loaded routing as nodes are added?

## 1.4. Contributions

| # | Contribution | Question |
|---|---|---|
| C1 | Sans-I/O planner for a multi-model page pipeline: EDF page ordering, memory-aware batch sizing from a calibrated cost model, model residency within a budget | RQ1 |
| C2 | Per-input OOM recovery: halve the batch, learn a per-input memory floor, fail only jobs that cannot fit an empty worker | RQ1 |
| C3 | Load-based placement of task kinds on workers sharing one GPU, keeping long-batch kinds apart from the first stages of a page | RQ2 |
| C4 | Output-length prediction and length-aware batching for autoregressive models | RQ3 |
| C5 | Deadline-aware admission control and a load sweep up to overload | RQ4 |
| C6 | (phase 2) State-aware dispatcher across GPU nodes, with a node-failure demo | RQ5 |
| C7 | Model-agnostic design: task contracts, model adapters, runtimes and workflows as plugins with a contract test suite; a new model needs an adapter and a profile, no planner change | E9 |
| C8 | Evaluation on OmniDocBench v1.6 against own baselines and an industrial baseline (Triton dynamic batching or PaddleX serving), same models and GPU | E1–E9 |

## 1.5. Out of scope

- Simulators: every number comes from real runs.
- Model tiers or quality-for-speed trade-offs: the model set is fixed (PP-StructureV3 defaults; text recognition in FP16, formula in FP32).
- Training or fine-tuning models.
- Generic high availability (leader election, consensus, durable queues beyond what the phase-2 demo needs).
- VLM-based parsers.
- Output formats beyond Markdown and JSON.

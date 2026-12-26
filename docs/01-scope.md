# 1. Scope

## 1.1. Problem

Modern document parsing is a pipeline of several deep models. PP-StructureV3 runs, per page:

1. layout detection (PP-DocLayout_plus-L) on the page;
2. text detection (PP-OCRv5_server_det) on the page;
3. text recognition (PP-OCRv5_server_rec) on every detected line;
4. table recognition (SLANet_plus) on every table region;
5. formula recognition (PP-FormulaNet_plus-L) on every formula region.

Serving this to many clients on a small GPU has problems that a single-model server does not have:

- **The work of a page is unknown until layout runs.** A page may hold no formulas or thirty.
- **Costs differ by orders of magnitude.** On an RTX 5060 Ti a layout batch takes a few tens of milliseconds, a formula batch about a second and at worst tens of seconds, because one long formula holds the whole batch.
- **Weights and activations share the VRAM.** The weights of the five models are small (1.1 GiB in all), but at 4 GiB and below one large input can run out of memory. The batch size that fits one page fails on a larger one.
- **Documents differ in length.** A 46-page report blocks a 1-page receipt that arrived later.

## 1.2. Goal

Build a document-parsing system with a web page and an HTTP API that keeps as many per-job deadlines as it can under load, within a fixed VRAM budget and without OOM failures, and measure it correctly against simple baselines.

## 1.3. Questions the measurements answer

- **Q1 (single worker).** Within a fixed VRAM budget, how much do deadline ordering, memory-aware batching and budgeted model residency improve the on-time rate and throughput over first-come, first-served serving with fixed batches (B0, B1)? How low can the budget go?
- **Q2 (several workers, one GPU).** With the same total VRAM, do several workers, each under its own budget, finish more jobs on time than one? Should they share every model or split them?

## 1.4. What was built

| # | Part | Checked by |
|---|---|---|
| C1 | Sans-I/O planner for a multi-model page pipeline: EDF page ordering, batch sizes from a measured cost model, model residency within a budget | Q1 |
| C2 | Per-input OOM recovery: halve the batch, learn a memory floor per input, fail only jobs that cannot fit an empty worker | Q1 |
| C3 | Several workers on one GPU, each under its own VRAM budget, with every kind shared or a fixed split, and recovery from a dead worker | Q2 |
| C4 | Task contracts, model adapters, runtimes and workflows as plugins. A new model needs an adapter and a profile, no planner change (not yet shown with a swapped model, 05-plan §5.5) | contract tests |
| C5 | Evaluation on OmniDocBench v1.6 against own baselines, same models and GPU | E1–E3 |
| C6 | Web interface and HTTP API; metrics, dashboards and alerts (D-29, 07-environment §7.3) | by hand and in tests |

The mechanisms are known ones. What is new is combining them for this case and measuring which of them matter (09-related-work §9.8).

## 1.5. Out of scope

- Simulators: every number comes from real runs.
- Model tiers or quality-for-speed trade-offs. The model set is fixed: PP-StructureV3 defaults, with text detection capped at 1280 px, text recognition in FP16 and formula in FP32.
- Training or fine-tuning models.
- Admission control and overload handling, i.e. refusing or shedding jobs (built and dropped, D-21). E3 runs above one worker's capacity only to measure.
- Several GPUs or machines (a dispatcher was built and dropped, D-20).
- High availability: leader election, consensus, durable queues.
- VLM-based parsers.
- Output formats beyond Markdown (with its figures) and JSON.
- User accounts, and a document store that outlives the server.

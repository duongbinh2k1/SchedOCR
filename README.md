# SchedOCR

Deadline-aware scheduling and VRAM management for multi-model document parsing.

A document-parsing pipeline such as PaddleOCR PP-StructureV3 runs several deep models per page: layout detection, text detection, text recognition, table recognition and formula recognition. Served naively, long documents block short ones, and under a tight VRAM budget a single large input can run out of memory and fail its job.

SchedOCR places a planner between incoming documents and the GPU:

- pages are ordered by their job's deadline (EDF), so short documents are not stuck behind long ones;
- batch sizes are chosen from the VRAM actually free, using a calibrated cost model;
- models are loaded and evicted within a fixed VRAM budget;
- an out-of-memory error costs retries (a smaller batch, or one input with more room), not a crashed run; only an input that keeps failing fails its job;
- several worker processes can share one GPU, each under its own VRAM budget.

Status: built and tested; experiments E0–E3 are done (results: [docs/04-experiments.md](docs/04-experiments.md) §4.8; plan: [docs/05-plan.md](docs/05-plan.md)). Documentation: [docs/README.md](docs/README.md).

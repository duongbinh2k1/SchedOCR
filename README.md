# SchedOCR

Deadline-aware scheduling and VRAM management for multi-model document parsing.

A document-parsing pipeline such as PaddleOCR PP-StructureV3 runs several deep models per page: layout detection, text detection, text recognition, table recognition and formula recognition. Served naively, the models either all stay on the GPU (too much VRAM, nothing left for batching) or run page by page (long documents block short ones, the GPU idles between stages).

SchedOCR places a planner between incoming documents and the GPU:

- pages are ordered by their job's deadline (EDF), so short documents are not stuck behind long ones;
- batch sizes are chosen from the VRAM actually free, using a calibrated cost model;
- models are loaded and evicted within a fixed VRAM budget;
- an out-of-memory error costs one retry with a smaller batch, not a crashed run;
- with several worker processes on one GPU, the planner decides which worker runs which model, from the measured load;
- (phase 2) a dispatcher routes jobs across several GPU nodes from each node's state.

Status: built and tested; experiments under way (see [docs/05-plan.md](docs/05-plan.md)). Documentation: [docs/README.md](docs/README.md).

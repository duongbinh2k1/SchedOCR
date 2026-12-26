# SchedOCR

A document-parsing server for one GPU: send PDFs or page images, get text, titles, tables, formulas and figures in reading order, in the browser or over HTTP. It schedules by deadline and stays within a set amount of GPU memory.

A document-parsing pipeline such as PaddleOCR PP-StructureV3 runs several deep models per page: layout detection, text detection, text recognition, table recognition and formula recognition. Served naively, long documents block short ones, and under a tight VRAM budget a single large input can run out of memory and fail its job.

SchedOCR places a planner between incoming documents and the GPU:

- pages are ordered by their job's deadline (EDF), so short documents are not stuck behind long ones;
- batch sizes are chosen by what the VRAM budget still holds, from measured memory costs;
- models are loaded and evicted within a fixed VRAM budget;
- an out-of-memory error costs retries (a smaller batch, or one input with more room), not a crashed run; only an input that keeps failing fails its job;
- several worker processes can share one GPU, each under its own VRAM budget.

## Use it

```bash
make setup && make setup-paddle            # once; a new machine: docs/07-environment.md §7.1
.venv/bin/schedocr serve --budget-gib 4    # then open http://localhost:8000
```

The page takes files, shows each page next to what was read from it, and shows what the engine is doing (its queues, the models in memory, GPU memory). The same over HTTP:

```bash
curl -F file=@doc.pdf localhost:8000/jobs            # {"job": "job-1", ...}
curl localhost:8000/jobs/job-1/result                # Markdown and blocks per page, once done
curl -o doc.zip localhost:8000/jobs/job-1/archive    # Markdown and its figures
```

There is no login: keep it on this machine or a trusted network. Jobs live as long as the server; `--out` also writes them to a folder.

## Status

Built and tested. Experiments E0–E3 are done: under load SchedOCR finishes more jobs on time than the simple baselines and fails none, but does not keep every deadline (E1 on two more traces, D-27, is still to run; results: [docs/04-experiments.md](docs/04-experiments.md) §4.8; plan: [docs/05-plan.md](docs/05-plan.md)). Documentation: [docs/README.md](docs/README.md).

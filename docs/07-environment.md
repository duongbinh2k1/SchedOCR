# 7. Environment

## 7.1. Development machine

- GPU: NVIDIA RTX 5060 Ti 16 GB (Blackwell, sm_120).
- OS: Windows with WSL2 (Linux kernel 6.x); the code runs inside WSL2.
- Software: Python 3.11–3.12; `paddlepaddle-gpu==3.4.0` (CUDA 12.9 build), `paddleocr==3.7.0`, `paddlex[ocr]==3.7.2`. PyTorch must never be installed in the same venv.
- Model weights live in `./models` (`PADDLE_PDX_CACHE_HOME`, PaddleX layout `official_models/<name>/`); point elsewhere with `SCHEDOCR_MODEL_DIR` or a symlink. The directory is not committed.
- GPU tests: `make test-gpu` (contract tests spawn one process per model, since a budget is set once per process). The GPU must be free of other processes.

Running experiments:

```bash
schedocr trace results/traces/mixed_l025.jsonl --jobs 30 --pages-per-s 0.25 --mix mixed
schedocr replay results/traces/mixed_l025.jsonl --out results/runs/mixed_b2_4g --baseline B1 --budget-gib 4
schedocr report results/runs/mixed_b2_4g results/runs/mixed_p_4g
```

A trace is JSON lines (a `meta` header, then one job per line with its arrival time and pages, paths relative to `--pages-root`). `--each-page-once [--limit N]` makes the quality-run trace. A result directory holds one run: `config.json` (resolved configuration and trace header), `events.jsonl`, `pages/*.md` (named after the source image, for scoring) and `documents.jsonl` (blocks per page); `replay` refuses a directory that already holds a run unless `--overwrite`. `--baseline` sets every policy switch (`B0`, `B1`, `P`, `P+admission`); `--set switch=value` overrides one (e.g. `--set order=fifo` for an ablation, `--set placement=fixed`). `report` computes the metrics of 04-experiments §4.5 from the event log and writes `metrics.json`.

## 7.2. WSL2 limits

- **No per-process VRAM in NVML.** WSL2 does not report memory per process, so the budget is enforced inside each worker with Paddle's allocator limit (`FLAGS_gpu_memory_limit_mb`) and checked from whole-GPU NVML readings, taken while the worker is the only GPU process.
- **Sysmem fallback.** When the whole GPU is full, the Windows driver silently spills to system RAM instead of failing. Budgets keep the GPU below capacity, so this only matters for runs that fill the GPU; for those, set "CUDA – Sysmem Fallback Policy" to "Prefer No Sysmem Fallback" in the NVIDIA control panel and restart WSL.
- **`make check-budget`** (`BUDGET_GIB=4` by default) first runs `env-check`, then fills a fresh worker's allocator in 64 MiB chunks: the allocator must refuse within one chunk of its limit, the worker's device memory (NVML, read again after 1 s because WSL2 readings lag) must stay within the budget + 64 MiB, and the GPU below capacity − 512 MiB. It must pass before every budget experiment.
- Other GPU users (e.g. image-generation tools) must be stopped before experiments; `make env-check` reports GPU processes and free memory.

## 7.3. Rented GPUs (phase 2)

- Linux hosts without WSL2: per-process VRAM is visible in NVML, so budgets can be cross-checked directly.
- Same Paddle versions; profiles must be re-measured per GPU model.
- Keep machine type, driver and CUDA versions in every result directory.

On one machine, nodes are emulated: `scripts/e5.sh` starts `schedocr dispatch` and N `schedocr node` processes with one worker each on the local GPU, and for the failure demo kills one node a minute into the trace. On real machines the same two commands run: `schedocr node --name n1 --dispatcher tcp://HOST:5600 --out …` on each GPU machine (with the code, models and dataset at the same paths), `schedocr dispatch TRACE --nodes n1,n2 --bind tcp://0.0.0.0:5600 --out …` on one, the port reachable from the nodes (an SSH tunnel for rented GPUs). `schedocr report OUT` gives the end-to-end metrics; `OUT/n1`, `OUT/n2`, … hold each node's run.

## 7.4. Evaluation environment

OmniDocBench's official scorer pins old libraries (numpy 1.24, pandas 2.0), so it runs out of process (`bench/quality.py`), from its source at a pinned commit (`external/OmniDocBench`, D-11):

```bash
make setup-eval                                   # clone at the pinned commit, .venv-eval
schedocr reference results/traces/q100.jsonl --out results/runs/q100_ref
schedocr score results/runs/q100_ref results/runs/q100_b0_8g [--cdm]
```

`score` scores `pages/*.md` of each result directory against the annotations of those pages only, and writes `score/` (scorer configuration, log, raw results, `scores.json`). Without `--cdm` it runs in `.venv-eval` and scores formulas by edit distance. CDM needs TeX Live, ImageMagick and Ghostscript, so `--cdm` runs the official Docker image (`ghcr.io/zeng-weijun/omnidocbench-eval:repro-ubuntu2204`, about 32 GB) with the pinned source mounted over the image's copy; Overall needs CDM.

`reference` runs PaddleOCR's own `PPStructureV3` on a trace's pages with the catalog's models and text-detection limit, the stages SchedOCR does not schedule switched off, and its own precision (FP32).

The industrial baseline (D-12; built, not in the experiment set, D-15) replays a trace through the same pipeline as PaddleX serving would, one job at a time, under a VRAM budget; `report` and `score` read its result like a replay:

```bash
schedocr paddlex-serving results/traces/mixed_j20_l015.jsonl --out results/runs/e6_paddlex_8g --budget-gib 8
```

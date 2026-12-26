# 8. Decisions

Context, decision and consequences, newest last. Superseded entries keep only what is needed to follow the later ones.

### D-01 · 2026-12-15 · Scope (partly superseded by D-15, D-19, D-20, D-21)

- **Decision:** one planner whose baselines are switch combinations, no simulator (every number from real runs), no model tiers. The first plan also had automatic placement, output-length batching, admission control, an industrial baseline, and a dispatcher across several GPUs.
- **Consequences:** 01-scope has the scope that remains; anything else needs a new entry first.

### D-02 · 2026-12-15 · Centralized node, dispatcher above for several GPUs (dispatcher removed, D-20)

- **Decision:** one planner per node, owning every decision for its GPU, since VRAM is local to a machine and a second planner on the same machine gives no fault tolerance. A dispatcher above it for several GPUs.

### D-03 · 2026-12-15 · VRAM budget through Paddle's allocator limit

- **Context:** WSL2's NVML has no per-process memory. Paddle's `FLAGS_gpu_memory_limit_mb` stops allocations exactly at the limit, and models keep working after an OOM.
- **Decision:** worker budget = memory outside the allocator + allocator limit (02-architecture §2.4). `FLAGS_gpu_allocator_retry_time=1`, as the default 10 s wait stalled the GPU for ~10.5 s per OOM.

### D-04 · 2026-12-15 · Order pages by deadline, not by model grouping

- **Context:** grouping all pages of a kind across jobs saves model switches but makes short jobs wait behind long ones.
- **Decision:** EDF at task level, with a deadline per job of arrival + 10 s + 5 s × pages.
- **Why these numbers:** no real service level was given, so the rule was set by hand and checked later against the measured speed. P at 4 GiB takes 3.6 s per page on a burst (0.275 pages/s), so 5 s leaves about 1.4×; the 10 s base covers a short wait and a model load. Not every deadline can be met: one page with heavy formulas can take 25 s alone, against 15 s.
- **Consequences:** results depend on the rule: a looser one raises every on-time rate. It is the same for every system and run. `schedocr serve --slo-base-s --slo-per-page-s` sets another.

### D-05 · 2026-12-15 · Per-input OOM recovery

- **Decision:** recover from OOM per input (03-design §3.7), because one large page can stop a run or fail a whole job. Stall detection ends a run that stops progressing.

### D-06 · 2026-12-15 · Precision: text recognition FP16, formula FP32

- **Decision:** `text_rec` FP16, everything else FP32. FP16 text recognition keeps quality and is faster; FP16 formula recognition crashes on long formulas of some OmniDocBench pages (decoder position overflow, an unrecoverable CUDA error).

### D-07 · 2026-12-15 · Automatic placement of task kinds on workers (superseded by D-19)

- **Decision:** place kinds from measured load, since a fixed split fits one workload mix only and sharing loads every model twice. The fixed split and `shared` are the baselines.

### D-08 · 2026-12-15 · Batch mates with similar input sizes

- **Decision:** choose batch mates of similar padded size (03-design §3.5), because padding to the largest input wastes memory and time, notably for text lines of very different widths.

### D-09 · 2026-12-15 · Models, runtimes and pipelines as plugins

- **Context:** trying another model or runtime should not touch the planner.
- **Decision:** fixed task contracts per kind, and `ModelAdapter`, `Runtime` and `Workflow` interfaces with a name registry (03-design §3.12). A model is usable only after it passes the contract tests and has a profile on the target GPU.
- **Consequences:** growth is by new files and config. No model swap has been done to show it (05-plan §5.5).

### D-10 · 2026-12-16 · Page assembly with PaddleX's code; its extra recognitions are planner tasks

- **Context:** PP-StructureV3's assembly is about 4,000 lines of heuristics in PaddleX, and it calls the text recognizer itself for about half of OmniDocBench pages. Calling a model from assembly would bypass the planner and the budgets.
- **Decision:** reuse PaddleX's pure-Python assembly code in CPU processes. Its recognitions become tasks of the page, which is then assembled again (at most 3 attempts). Model inputs are cut as the reference pipeline cuts them: running detection in parallel with layout on the unpainted page lost text next to inline formulas (text edit distance +0.0035 on 100 pages).
- **Consequences:** given the same model outputs, quality is the reference pipeline's. The assembler depends on PaddleX 3.7.2 internals, so an upgrade needs a new check against the reference.

### D-11 · 2026-12-16 · Quality scoring and the reference

- **Decision:** score with OmniDocBench's official evaluation at commit `3b9b0bb6c778fff2a28c9123e2616443f1888296`, against `PPStructureV3` with the same models. A system matches the reference when Overall is within 1 point and no headline metric is clearly worse.
- **Consequences:** on 100 random pages the reference had Overall 77.93 (text ED 0.0848, CDM 96.85, TEDS 45.42) and B0 at 8 GiB 78.14 (0.0840, 96.85, 45.97); reading-order ED was 0.2577 against 0.2569. The scorer was removed by D-15; D-28 scores saved pages.

### D-12 · 2026-12-16 · Industrial baseline: PaddleX serving behaviour

- **Decision:** replay PaddleX's serving behaviour (one pipeline, one request at a time) under the same VRAM budget. A Triton ensemble would be a project of its own.
- **Superseded** by D-15: removed.

### D-13 · 2026-12-16 · Output-length model: log-linear on ink hints

- **Decision:** predict a formula's output length from its size and ink features. Offline on 2066 formulas the held-out rank correlation was 0.90, against 0.79 for area alone.
- **Superseded** by D-15: removed.

### D-14 · 2026-12-16 · Headroom for memory that grows outside the allocator

- **Context:** with a full allocator, a worker's device memory went over its budget: up to 4120 MiB at 4 GiB and 3173 MiB at 3 GiB. The idle context is 203 MiB; the excess grows over a run (kernels loaded per shape, library workspaces).
- **Decision:** the part of a budget outside the allocator is the measured idle context plus 64 MiB (`RUN_GROWTH_BYTES`), for the allocator limit and the planner alike.
- **Consequences:** runs without the headroom used 0.5–1.3 % more device memory than their budget; with it, P at 3 GiB peaked at 3033 MiB. Every reported run comes after this decision.

### D-15 · 2026-12-17 · A smaller experiment set

- **Context:** the first plan had nine experiments with three repeats each, several days of GPU time. In E1 the second repeat at 12 GiB matched the first (on-time jobs 7, 7 and 10–11 for B0, B1, P).
- **Decision:** one run per configuration by default, repeats where a gap is near noise. Dropped with their code: output-length prediction, the model swap, the industrial baseline and the quality scorer.
- **Consequences:** the model swap and the comparison with an industrial system are not measured (05-plan §5.5).

### D-16 · 2026-12-17 · E3 above one worker's capacity, E2 repeated

- **Context:** at 0.8× capacity one worker kept up, so E3 could not show an effect of several workers. On the formula trace long jobs were never on time in any cell, since a formula-heavy page needs more than 5 s. In E2, P at 4 GiB gave 14 and then 10 jobs on time on the same trace.
- **Decision:** E3 runs the mixed trace at 1.5× capacity, the formula trace is dropped, and E2 is repeated three times.

### D-17 · 2026-12-17 · Traces offer exactly the load they are named after

- **Context:** arrivals were drawn for the average job size, but jobs range from 1 to 46 pages, so a short trace offered far from the load asked for (E1 1.0× capacity instead of 0.8×, E3 0.7× instead of 1.5×).
- **Decision:** the generator scales the arrival times so that a trace offers exactly the requested load (`time_scale` in the trace header).
- **Consequences:** every run of E1 to E4 before this decision is discarded.

### D-18 · 2026-12-18 · Placement: declared long-batch kinds stay long-batch (superseded by D-19)

- **Decision:** a kind whose adapter declares `autoregressive` counts as long-batch for the whole run. Before, formula's average batch time kept crossing the threshold, and the workers' kinds changed 16 times in a run of 450 s.

### D-19 · 2026-12-18 · Automatic placement removed

- **Context:** in E3 (1.5× capacity, one run per cell) automatic placement did not beat sharing every kind: 2×4 shared had 0.95 on time, 2×4 auto 0.75 before D-18 and 0.80 after, 3×4 auto 0.85 and 0.65, still changing 29 times in a run. Formula takes most of the GPU time, so a worker of its own becomes the bottleneck, and every change reloads models.
- **Decision:** remove it. Placement is decided at start, `shared` or `fixed`; P uses `shared`. H2 and Q2 are restated as one worker against several on the same total VRAM.

### D-20 · 2026-12-18 · One GPU only: the multi-node dispatcher removed

- **Context:** on nodes emulated on one GPU (E5), round-robin, least-loaded and state-aware routing gave 0.80–0.85 on time alike, and a node killed mid-run lost no job. Real nodes need rented GPUs.
- **Decision:** remove the dispatcher and E5. Several GPUs are future work.

### D-21 · 2026-12-18 · Admission control and the overload experiment removed

- **Context:** E4 swept the load at 4 GiB (0.5, 1, 2× capacity). P was on time more often than B1 at every load, and admission control added little: 0.95 against 0.90 at 0.5×, 0.60 against 0.55 at 1×, the same at 2×. At 2× P's goodput fell below B1's, because EDF keeps serving jobs that are already late.
- **Decision:** remove admission control and E4. Every job that arrives is accepted; overload, and EDF's weakness there, are future work.

### D-22 · 2026-12-18 · Product and bench apart; measure through the server

- **Decision:** two packages in one repository: `schedocr`, the product, and `schedocr_bench`, which measures it from outside through its HTTP server. Before, the code that builds a node lived in the bench.
- **Consequences:** reported numbers come from the deployed path. Earlier results are archived.

### D-23 · 2026-12-19 · When a run through the server counts

- **Context:** the HTTP replay matched the in-process one on the E1 trace (P, 4 GiB: 9 of 20 jobs on time in both), but its client sent late, because a long `asyncio.sleep` oversleeps by about 1 ms per second under WSL2.
- **Decision:** the client sleeps in 50 ms steps, and the arrival lag from the server's stamps decides whether a run counts. Every run that started gets a verdict, and one that broke off is made again. The in-process replay is removed.

### D-24 · 2026-12-19 · Before the final rerun: a new profile, repeats, fixes from review

- **Decision:** profile again with the current tool (`configs/profiles/rtx5060ti_20261219.yaml`, the default from now on). A batch OOM sets a permanent ceiling only when the batch failed with all the room the worker can give the model. A dead worker restarts in the background. E2 and E3 run three repeats, E1 one. A run counts only if processes used at most 1 GiB of the GPU when it started, the driver's reservation (about 260 MiB here) apart.
- **Consequences:** every earlier number is superseded, and E0–E3 are run again.

### D-25 · 2026-12-20 · Review before the rerun: a gate that discards fewer runs, crashed runs retried, text-line sizes

- **Context:** with about 20 jobs the p99 of the arrival lag is the slowest job, so one hiccup of 67 ms discarded a 20-minute run.
- **Decision:** a run is reported if arrival lag p95 ≤ 50 ms and no job is over 500 ms, and a crashed run is tried again at once, up to 3 tries. A failed restart is retried within `MAX_RESTARTS`. A text-line task has the size of the recognizer's input instead of the bounding box.
- **Consequences:** E0–E3 run again on this code.

### D-26 · 2026-12-21 · E2 also at 3 GiB

- **Context:** on the E2 trace at 4 GiB the full planner evicts a model 0–8 times a run, too few to show whether lookahead helps.
- **Decision:** run E2 again at 3 GiB, all five cells, three repeats, same trace and commit. There P evicts 35–62 times a run, and lookahead still shows no gain over LRU (04-experiments §4.8).

### D-27 · 2026-12-26 · E1 on two more traces, rule fixed before the runs

- **Context:** each experiment replays one trace, and in E1 the gain of P over B1 comes from a few jobs, so it may depend on the documents drawn.
- **Decision:** P and B1 at 8 GiB (no memory pressure) and 4 GiB (OOMs, where H1 was rejected) on two more traces, one run each: `scripts/e1_traces.sh 0.275`. Settings as in E1, with seeds 14 and 15, the next after those in use. B0 is not run: it is within one job of B1 at these budgets in E1. E2 and E3 stay on one trace, which is stated as a limit.
- **Rule, written before the runs,** each budget on its own. It is shortened here, with one fact corrected (how often B1 had run); the wording from before the runs is in this file at `4328b30`.
  1. *On-time part of H1 at 8 GiB, against B1.* A lead of 4 or more jobs counts as more than noise, since repeats of P differ by 3 at most (E2). This is a rough line: B1 ran twice in one cell only (3 GiB: 3 jobs on time, then 5), and planners with one part switched off spread by up to 5. If P leads by 4 or more on both new traces, this part is shown on three traces, as it leads by 4 on E1's (11 against 7). If P leads on both, but by less than 4 on one or both, it is reported as "ahead on three traces, by more than noise on n of them". If P does not lead on one of them, it is reported as depending on the trace, and rejected as a general statement.
  2. *At 4 GiB* H1 stays rejected as stated, whatever the new traces give. If P leads on both, that is reported as a consistent direction; if not, no direction is claimed.
  3. *Zero failures* is judged apart. One job failed by P on a new trace, at either budget, rejects this part of H1. This is stricter than 04-experiments §4.2, which asks for a job that a baseline completes.
  4. *Always reported,* also where P is worse: goodput, failed jobs, short and long jobs on time.
  5. *Test.* Two-sided sign test over jobs, P against B1 (`schedocr-bench compare`), for the two new traces alone and for all three. An indication only, since jobs of one trace share a queue.
  6. *No repeats,* however close the result: repeating only the close cells would be a choice made after seeing them (an exception to 04-experiments §4.1). A run that fails its memory or arrival check is run again, and the first one that passes counts.
  7. *Disturbed runs.* The CPU other programs use is logged every 10 s (`results/e1_traces.cpu.log`). A run in which they used more than 2 of the 16 cores for over a minute in all, or less than 90 % of which was sampled, is run again at once, by the script and from the log alone. Runs set aside, for this or under 6, count for nothing above; what they showed is mentioned. That no Windows program was busy is not checked.
- **Consequences:** the runs are at `4328b30`, in a git worktree, so that work on the server could go on. The code there differs from E1's, but takes the same decisions in such a run.
- **Outcome** (04-experiments §4.8): rule 1, ahead on three traces, by more than noise on two of them (leads of 4, 3 and 8 jobs); rule 2, a consistent direction, H1 still rejected at 4 GiB; rule 3, no job failed by P. No run was disturbed; one was run again under rule 6.

### D-28 · 2026-12-26 · Output quality scored from the saved pages

- **Context:** P's Markdown differs from B0's on more than half the pages, and D-15 had left its quality open.
- **Decision:** score the Markdown that runs already saved, with OmniDocBench's evaluation (`scripts/quality.py`). Without CDM, so formulas are compared by edit distance only.
- **Consequences:** B0, B1 and P agree to the third decimal (04-experiments §4.8).

### D-29 · 2026-12-26 · A web interface, served by the engine

- **Context:** the engine had an HTTP API and dashboards for operators, but nobody could use it without `curl`.
- **Decision:** a web page served by `schedocr serve`: plain HTML, CSS and JavaScript, no framework, no build step, nothing loaded from other sites. It uses only the public API.
  - The server draws the page images as it draws them for the models, so the marked boxes fit. For this it keeps the uploads of done jobs, up to a limit.
  - Documents are untrusted: their text enters the page only as text, tables are rebuilt from the few tags they need, and a content security policy allows only the page's own scripts.
  - The Engine page shows what the engine is doing now; history, percentiles, alerts and logs belong in Grafana.
- **Not done:** accounts, jobs that survive a restart, editing the text (01-scope §1.5).
- **Consequences:** the planner, the workers and the node loop are unchanged; assembly also encodes the figures. E0–E3 were measured before this.

### D-30 · 2026-12-26 · Limits around the planner, not a new planner

- **Context:** the preference for a resident model does not bound the work that goes first, so all page images of a job can be in memory at once and an urgent job can wait for a long one (03-design §3.15). A call that hung in a library was noticed only once nothing else moved either.
- **Decision:** the planner stays as it was measured, with limits around it. A job is limited to 1000 megapixels at intake, and a hung assembly, batch or model load ends its own process (02-architecture §2.5).
- **Not done:** bounding the work the preference may put first. It is the better fix, but it changes every P run of E1–E3 (05-plan §5.5).
- **Consequences:** no measured run comes near the limits (the largest job had 320 megapixels), so the results stand.

### D-31 · 2026-12-26 · What had grown by addition is made whole

- **Decision:** one mechanism for each concern.
  - `schedocr-bench attempt` makes, keeps or repeats a run, with the CPU check of D-27 for every run.
  - Calls that may crash or hang go through `processes.py`, one call per process at a time, so a process that ends takes down only its own call. PDFs are read this way too: one crowded page (half a minute) held up the node loop. Images stay in threads, as in E0–E3.
  - All time limits are in `timeouts.py`.
  - A block of a page has a role, and the web page knows only roles.
- **Consequences:** the planner decides as before: old and new give the same commands in the same order over 999,867 recorded commands and events of random workloads, so E0–E3 need no rerun. For the scripts the 62 reported runs count as made by other code (04-experiments §4.7). A page now waits for a free assembly process before its image is sent, which costs some 10 ms (estimated, not measured).

### D-32 · 2026-12-26 · A job id is used once

- **Context:** a client could send a job under the id of one that had failed or was forgotten, and whoever still held something of the first could take the second for it.
- **Decision:** an id names one job for as long as the server runs. Sending it again is refused (409), also after `DELETE`. An upload that was refused leaves its id free.
- **Consequences:** a client that retries a failed document needs a new id, or none. The server keeps the ids it has seen, about 100 bytes each. Ids start again after a restart, so `--out` takes a new folder each time.

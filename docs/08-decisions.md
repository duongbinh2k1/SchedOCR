# 8. Decisions

Each entry: context, decision, consequences. Newest last.

### D-01 · 2026-12-15 · Scope (partly superseded by D-15, D-19, D-20, D-21)

- **Decision:** one planner whose baselines are switch combinations, no simulator (every number from real runs), no model tiers. Single-node core (C1, C2), several workers on one GPU (C3; automatic placement dropped, D-19), admission control with load sweep (C4), evaluation against own baselines (C7); phase 2 state-aware dispatcher across rented GPUs (C5); model-agnostic design (C6, D-09). Output-length batching and an industrial baseline were in this scope until D-15.
- **Consequences:** see `01-scope.md`; anything else needs a new entry first.

### D-02 · 2026-12-15 · Centralized node, dispatcher above for several GPUs (dispatcher removed, D-20)

- **Context:** one GPU at hand; a replicated planner on the same machine gives no fault tolerance (the machine is the failure unit). VRAM is local to a machine, so VRAM decisions must stay on the node.
- **Decision:** one planner per node, owning every decision for its GPU. Several GPUs are served by a dispatcher that routes whole jobs by node state. No consensus or replicated dispatcher; failure handling only as a node-failure demo.

### D-03 · 2026-12-15 · VRAM budget through Paddle's allocator limit

- **Context:** WSL2's NVML has no per-process memory. `FLAGS_gpu_memory_limit_mb` stops allocations exactly at the limit (`MemoryError`), models keep working after an OOM, and memory outside the allocator is ~200–230 MiB.
- **Decision:** worker budget = outside-allocator memory + allocator limit; `FLAGS_gpu_allocator_retry_time=1` (the default 10 s wait stalled the GPU for ~10.5 s per OOM); `check-budget` before experiments.
- **Consequences:** the budget is experimental setup, not a contribution.

### D-04 · 2026-12-15 · Order pages by deadline, not by model grouping

- **Context:** grouping all pages of a kind across jobs saves model switches but makes short jobs wait behind long ones.
- **Decision:** EDF at task level with per-job deadline arrival + 10 s + 5 s × pages.
- **Why these numbers:** no real service level was given; the rule was set by hand and later checked against the measured speed: P at 4 GiB finishes 0.275 pages/s on a burst (E0 capacity, model loads, OOMs and assembly included), 3.6 s per page, so 5 s per page leaves about 1.4× while the node keeps up; the 10 s base covers a short job's wait in the queues and a model load. This does not promise that every job meets its deadline: one page with heavy formulas can take 25 s alone against 15 s, and at 0.8× capacity P at 4 GiB is on time for 45 % of E1's jobs. More miss it under load or at small budgets, where the systems compared differ. The same rule holds for every system and run.
- **Consequences:** the rule is the server's default; `schedocr serve --slo-base-s --slo-per-page-s` sets another for a real service level (each run records its rule in `/info`, `slo`). Results depend on it: a looser rule raises every on-time rate.

### D-05 · 2026-12-15 · Per-input OOM recovery

- **Context:** OOM depends on the input: one large page can stop a run or fail a whole job; failing a job while its pages are still being registered can orphan the later pages and hang a run.
- **Decision:** as in `03-design.md` §3.7; jobs are registered fully before any task is queued; stall detection ends a run that stops progressing.

### D-06 · 2026-12-15 · Precision: text recognition FP16, formula FP32

- **Context:** FP16 text recognition keeps quality and is faster. FP16 formula recognition crashes on long formulas (decoder position overflow → unrecoverable CUDA error) on some OmniDocBench pages; FP32 handles them.
- **Decision:** `text_rec` FP16, everything else FP32.

### D-07 · 2026-12-15 · Automatic placement of task kinds on workers (superseded by D-19)

- **Context:** a fixed split of kinds fits one workload mix only; running every kind on every worker loads every model twice and runs out of memory at small budgets. Balancing load alone keeps throughput but loses deadlines: layout and text detection wait behind multi-second formula batches. Waiting to measure every kind before placing leaves the first jobs behind formula batches, and re-placing freely makes kinds move back and forth.
- **Decision:** the rules in `03-design.md` §3.10; fixed split and shared remain as baselines.

### D-08 · 2026-12-15 · Batch mates with similar input sizes

- **Context:** padding to the largest input in a batch wastes memory and time, notably for text lines of very different widths.
- **Decision:** choose batch mates of similar padded size (§3.5).

### D-09 · 2026-12-15 · Models, runtimes and pipelines as plugins

- **Context:** trying another model (or running one on another runtime) should not touch the planner; VRAM budgets must stay correct whatever runtime runs a model.
- **Decision:** fixed task contracts per kind; `ModelAdapter`, `Runtime` and `Workflow` interfaces with a name registry (03-design §3.12). Adapters declare `max_batch`, resize rule and `autoregressive`. A model is usable only after it passes the contract test suite and has a profile on the target GPU. Only the Paddle runtime and the PP-StructureV3 adapters and workflow are written at first; plugin discovery from installed packages is left out until needed.
- **Consequences:** growth is additive (new files and config). A model swap would show the planner adapts without changes (not done, 05-plan §5.5).

### D-10 · 2026-12-16 · Page assembly with PaddleX's code; its extra recognitions are planner tasks

- **Context:** PP-StructureV3's assembly (reading order, block grouping, table cells, Markdown) is about 4,000 lines of heuristics in PaddleX, and it calls the text recognizer itself while assembling (about half of OmniDocBench pages need a few such reads). Rewriting it would change quality; calling a model from assembly would bypass the planner and the VRAM budgets.
- **Decision:** the PP-StructureV3 assembler reuses PaddleX's pure-Python assembly code behind the `Assembler` interface, in CPU processes. Its recognitions are returned as task requests; the planner runs them as tasks of the page and the page is assembled again (at most 3 attempts). Model inputs are cut as the reference pipeline cuts them (03-design §3.12); an earlier version ran detection in parallel with layout on the unpainted page and lost text next to inline formulas (text edit distance +0.0035 on 100 pages).
- **Consequences:** quality is the reference pipeline's given the same model outputs; the assembler depends on PaddleX 3.7.2 internals, so upgrading PaddleX means re-checking assembly against the reference pipeline. A page is done only once assembled, so latency includes assembly.

### D-11 · 2026-12-16 · Quality scoring and the reference

- **Context:** the systems compared must parse as well as PaddleOCR's own pipeline; OmniDocBench's scorer pins old libraries, and its formula metric (CDM) needs a TeX installation.
- **Decision:** OmniDocBench v1.6 scored with the official evaluation at commit `3b9b0bb6c778fff2a28c9123e2616443f1888296`, out of process: `.venv-eval` without CDM, the official Docker image with the pinned source mounted over it for CDM (`bench/quality.py`). The reference is `PPStructureV3` with the catalog's models and text-detection limit, the stages SchedOCR does not schedule switched off (`bench/reference.py`). A system matches the reference when Overall is within 1 point and no headline metric is clearly worse.
- **Consequences:** first check, 100 random pages (`schedocr trace --each-page-once --limit 100 --seed 0`): reference Overall 77.93 (text ED 0.0848, CDM 96.85, TEDS 45.42), B0 at 8 GiB 78.14 (0.0840, 96.85, 45.97); reading-order ED 0.2577 vs 0.2569. The venv and Docker runtimes give identical non-CDM scores. Getting there needed the reference's exact inputs (formula painting, truncated crops).
- **Superseded** by D-15: removed.

### D-12 · 2026-12-16 · Industrial baseline: PaddleX serving behaviour

- **Context:** a comparison with an industrial serving system with the same models, GPU and budget. Triton with per-model dynamic batching would need PP-StructureV3 rebuilt as a Triton ensemble (layout, then per-region models, then assembly), a project of its own. PaddleX's serving wraps one pipeline instance and answers one request at a time.
- **Decision:** the baseline is PaddleX serving behaviour, replayed in process (`bench/paddlex_serving.py`, `schedocr paddlex-serving`): one `PPStructureV3` with the reference's options, the same VRAM budget as a worker (the Paddle allocator limit from `BudgetSplit`), warmed up on one page before the clock starts, jobs first come first served, pages one after another. It writes the same events and Markdown as a replay.
- **Consequences:** no HTTP or image encoding costs, which favours the baseline. It shows what the pipeline alone does under load; Triton stays possible later if time allows.
- **Superseded** by D-15: removed.

### D-13 · 2026-12-16 · Output-length model: log-linear on ink hints

- **Context:** §3.8 planned gradient-boosted quantile trees on region features.
- **Decision:** log-linear least squares on log width, log height and `log1p` of hints computed in the worker (connected ink components, inked share), fitted from logged runs (`schedocr fit-length`) and stored in the profile.
- **Consequences:** offline on 2066 OmniDocBench formulas (LaTeX length as the target), held-out rank correlation 0.90 against 0.79 for area alone; in P's batch window, the sum of the longest output per batch drops from 43753 (closest area) to 37442 (oracle 31381, FIFO 57068). Trees stay an option if real runs show a gap.
- **Superseded** by D-15: removed.

### D-14 · 2026-12-16 · Headroom for memory that grows outside the allocator

- **Context:** in E1, the device memory a worker used went over its budget when the allocator was full: up to 4120 MiB at 4 GiB and 3173 MiB at 3 GiB (4587 of 4648 batches of B1 at 4 GiB). The idle context, re-measured after every model had run once, is still 203 MiB, so the excess appears only while running and grows over a run (kernels loaded lazily per shape, library workspaces).
- **Decision:** the part of a budget outside the allocator is the measured idle context plus 64 MiB (`RUN_GROWTH_BYTES`); the planner's accounting uses the same amount. Profiling now measures the context after every model has run, and collects inputs level by level (the det-after-layout workflow had left text recognition without inputs).
- **Consequences:** without the headroom, runs used 0.5–1.3 % more device memory than their budget; with it, a check run of P at 3 GiB peaked at 3033 MiB. Every reported run comes after this decision.

### D-15 · 2026-12-17 · A smaller experiment set

- **Context:** the first plan had nine experiments with three repeats each, several days of GPU time. In E1 the second repeat at 12 GiB matched the first (on-time jobs 7, 7 and 10–11 for B0, B1, P), so repeats added time and little information.
- **Decision:** one run per configuration by default (`REPEATS=n` where a gap is near noise). Experiments renumbered E0–E5: E0 checks and capacity, E1 budget, E2 ablation, E3 workers and placement (1×8, 2×4, 3×4), E4 load (0.5, 1, 2× capacity), E5 emulated nodes (1, 2, 3 nodes at 4 GiB). Dropped, with their code: output-length prediction and P+length, the model swap, the industrial baseline (PaddleX serving), the quality scorer and reference run (`score`, `reference`, `setup-eval`). Q3 (output length), its contribution and the hypotheses on output length and on the industrial baseline are removed; the later ones are renumbered. E0 measures capacity on the mixed and formula mixes only.
- **Consequences:** under a day of GPU time for E2–E5; a smaller code base. The quality of P's output and the comparison with an industrial system are no longer measured (05-plan §5.5). D-11, D-12 and D-13 are superseded.

### D-16 · 2026-12-17 · E3 above one worker's capacity, E2 repeated

- **Context:** at 0.8× one worker's capacity every E3 run ended with the last arrival (about 910 s on the mixed trace, 3570 s on the formula trace) at the same throughput: one worker kept up, so several workers or a placement could not show. On the formula trace, long jobs were never on time in any cell (a formula-heavy page needs more than the 5 s per page its deadline allows). In E2, P at 4 GiB gave 14 and then 10 jobs on time on the same trace, so gaps of a few jobs are within run-to-run noise.
- **Decision:** E3 runs the mixed trace at 1.5× capacity, one repeat; the formula trace is dropped, and E0 measures capacity on the mixed mix only. E2 is repeated three times.
- **Consequences:** about 1.5 h for E3 and 3 h more for E2. The formula-heavy mix stays in `schedocr-bench trace` but is not measured.

### D-17 · 2026-12-17 · Traces offer exactly the load they are named after

- **Context:** Poisson arrivals were drawn at the job rate of the average job size, but job sizes range from 1 to 46 pages, so a trace of 15–40 jobs offered far from the load asked for (all pages / last arrival): the E1 trace 1.0× capacity instead of 0.8×, the E2 trace 1.2×, the E4 traces 0.33, 0.67 and 1.34× instead of 0.5, 1 and 2×, the E3 trace 0.7× instead of 1.5×.
- **Decision:** the generator scales the drawn arrival times so that a trace offers exactly the requested load (gaps stay exponential; the factor is in the trace header, `time_scale`). E1, E2, E3 (20 jobs) and E4 are rerun on new traces.
- **Consequences:** every E1–E4 run before this decision is discarded; E1 and E2 cost about 12 h more.

### D-18 · 2026-12-18 · Placement: declared long-batch kinds stay long-batch (superseded by D-19)

- **Context:** in E3 with automatic placement, the kinds of the workers changed 16 times in a run of 450 s. Formula batches mostly take 0.3–0.5 s with some of several seconds, so formula's average batch crossed the 0.6 s threshold again and again: formula was given to the layout worker, then taken back at once (the isolation repair is not rate-limited), each time loading and evicting its model. Separately, a head kind heavier than a fair share could take every worker, so formula had to share one with it.
- **Decision:** a kind whose adapter declares `autoregressive` is long-batch for the whole run; a head kind never takes the last worker free of head kinds while there are long-batch kinds.
- **Consequences:** single-worker runs and `shared` / `fixed` are unchanged; the E3 `auto` cells are rerun.

### D-19 · 2026-12-18 · Automatic placement removed

- **Context:** in E3 (1.5× one worker's capacity, one run per cell), automatic placement did not beat every kind shared on both workers: 2×4 shared 0.95 on time, 2×4 auto 0.75 before D-18 and 0.80 after; 3×4 auto 0.85 before and 0.65 after, its placement still changing 29 times in a run. Formula takes most of the GPU time, so giving it a worker of its own makes that worker the bottleneck, and every change reloads models. A 4 GiB worker holds every model, so sharing costs nothing in memory.
- **Decision:** remove automatic placement (its code, the load statistics only it used, its tests, the E3 `auto` cells). Placement is decided at start: `shared` or `fixed`. P uses `shared`, which changes nothing for one worker. H2 and Q2 are restated as one worker against several on the same total VRAM.
- **Consequences:** the auto runs are deleted; E3 keeps 1×8 shared, 2×4 shared, 2×4 fixed and 3×4 fixed. Runs made before this decision record `placement=auto` for P; with one worker it never acted.

### D-20 · 2026-12-18 · One GPU only: the multi-node dispatcher removed

- **Context:** E5 ran the dispatcher on nodes emulated on one GPU: round-robin, least-loaded and state-aware routing gave 0.80–0.85 on time alike, and a node killed mid-run lost no job. Real nodes need rented GPUs, and the thesis question is scheduling and VRAM on one GPU.
- **Decision:** remove phase 2: the dispatcher, the node link and its protocol, the node report, the `node` and `dispatch` commands, E5, Q4, H4 and C5 (C6 and C7 become C5 and C6). D-01 and D-02 are superseded on that point. The E5 results are archived outside the repository.
- **Consequences:** the system and the thesis cover one GPU with one or several workers; several GPUs are future work.

### D-21 · 2026-12-18 · Admission control and the overload experiment removed

- **Context:** E4 swept the load at 4 GiB (0.5, 1, 2× capacity) for B1, P and P with admission. P was on time more often than B1 at every load, admission added little (0.95 against 0.90 at 0.5×, 0.60 against 0.55 at 1×, the same at 2×), and at 2× P's goodput fell below B1's because EDF keeps serving jobs already late. The thesis is kept to the budget and the workers on one GPU.
- **Decision:** remove admission control (`planner/admission.py`, the `admission` switch, P+admission, `job_admitted` / `job_rejected`, the per-page GPU time only it used), E4, Q3, H3 and C4 (C5 and C6 become C4 and C5). The E4 results are archived outside the repository.
- **Consequences:** every job that arrives is accepted. Overload behaviour, and EDF's known weakness there, are future work.

### D-22 · 2026-12-18 · Product and bench apart; measure through the server

- **Context:** the code that builds a running node lived in the bench, next to the memory watch and the metrics; jobs could only come from a trace of OmniDocBench pages. Serving systems keep one server and put datasets and load generation in a separate client.
- **Decision:** two packages in one repository: `schedocr` (core, planner, node, worker, profiling, an HTTP server and an offline `parse`) and `schedocr_bench` (dataset, traces, an open-loop HTTP client, a harness that starts one server per run, metrics, memory check, provenance, MLflow). The product never imports the bench. The server stamps arrival and deadline when a request is received. Prometheus and Grafana monitor the server; the event log stays the source of every reported number. E0–E3 are rerun through the server.
- **Consequences:** results before this decision are archived; numbers in the thesis come from the deployed path.

### D-23 · 2026-12-19 · When a run through the server counts

- **Context:** the HTTP replay matched the in-process one on the E1 trace (P, 4 GiB: 9 of 20 jobs on time in both), but its client sent late: one long `asyncio.sleep` oversleeps by about 1 ms per second under WSL2 (100 ms before a job 15 minutes in), and the first request paid for opening a connection (about 40 ms). A review also found that a stored trace was reused even when the generator now makes another, that a run that broke off (server not ready, stop timeout) left no verdict, and that a stopped memory sampler passed the memory check.
- **Decision:** the client sleeps in 50 ms steps and makes one request before its clock starts (send lag p99 about 1.5 ms, arrival lag p99 11 ms on the smoke trace). The lag that decides is the arrival lag, from the server's own stamps: p99 at most 50 ms. Every run that started gets a verdict; one that broke off is marked `CRASHED` and run again by the scripts. The memory check needs its sampler to have run (at least a quarter of the samples its duration allows). A stored trace must be what the generator makes now. The in-process replay is removed.
- **Consequences:** the E0 traces made before D-17 are regenerated; E0–E3 are rerun with these rules.

### D-24 · 2026-12-19 · Before the final rerun: a new profile, repeats, fixes from review

- **Context:** an independent review before rerunning E0–E3 found that the only profile was made by an earlier version of the profiling tool (before inputs level by level, the 30-page / 24-input rule and the context measured after every model), while 03 §3.3 describes the current one; that a batch OOM with other models resident set a permanent batch ceiling (one text-recognition OOM at 32 capped it below 32 for the rest of the run, even with the whole budget free); that restarting a dead worker froze the node loop for up to 5 minutes; that a stale single-input OOM could fail a resubmitted job of the same id; that mean and min–max over repeats were computed by hand; and that E3 had one repeat in D-16 but three in its report.
- **Decision:** profile again with the current tool (`configs/profiles/rtx5060ti_20261219.yaml`, the default from now on); a batch OOM sets a ceiling only when the batch failed with all the room the worker can give the model; a worker restarts in the background while the loop goes on; `schedocr-bench report` prints the mean and min–max over repeats of each configuration; E2 and E3 run three repeats each, E1 one (repeated where a gap is near noise, D-15). OOM counts are split into batch and load OOMs. A run is reported only if processes used at most 1 GiB of the GPU when it started (the driver's reservation, about 260 MiB here, apart); it waits up to 30 s for the previous run's processes to free it, else breaks off to be run again. A dead worker's process is killed if it does not exit before its replacement starts.
- **Consequences:** every earlier number is superseded; E0 measures capacity again on the new profile, and E1–E3 follow from it (about 20 GPU hours).

### D-25 · 2026-12-20 · Review before the rerun: a gate that discards fewer runs, crashed runs retried, text-line sizes

- **Context:** three independent reviews, run while E1 started, found no bug that changes a reported number, but rules that waste GPU time or blur a comparison: the arrival-lag gate at p99 is the slowest of ~20 jobs (one 67 ms hiccup discarded a 20-minute run); a `CRASHED` run waited for the script to be started again; a restart that failed to start left no event; the planner sized a vertical text line by its bounding box, not the turned crop the recognizer gets; removing EDF in E2 also removes the preference for a resident model.
- **Decision:** a run is reported if arrival lag p95 ≤ 50 ms and no job is over 500 ms; the scripts retry a `CRASHED` run at once (up to 3 tries, kept under `.crashed/`) and stop on a GPU busy twice in a row; a failed restart is a `worker_died` event and is retried within `MAX_RESTARTS`; a command found undeliverable makes no suspects of its tasks; text-line tasks take the recognizer input's size; each run records how often `/metrics` was scraped; the E2 "no EDF" cell is described as removing both mechanisms.
- **Consequences:** E0–E3 run again on this code (results of the stopped attempt are not used).

### D-26 · 2026-12-21 · E2 also at 3 GiB

- **Context:** on the E2 trace at 4 GiB the full planner evicts a model 0–8 times a run, so the cell without lookahead (LRU instead) has almost no victim to choose and cannot show whether lookahead helps (04-experiments §4.6). In E1, P evicts 37 times at 3 GiB.
- **Decision:** run E2 a second time at 3 GiB (`scripts/e2.sh capacity 3`), all five cells, three repeats, same trace and commit; `results/e2.txt` reports both budgets, and `scripts/e2.sh` takes several budgets in one call from then on (`scripts/e2.sh capacity 4 3`).
- **Consequences:** about 6 GPU hours more. At 3 GiB P evicts 35–62 times a run and lookahead still shows no gain over LRU (04-experiments §4.8).

### D-27 · 2026-12-26 · E1 on two more traces, rule fixed before the runs

- **Context:** each experiment replays one trace, and in E1 the gain of P over B1 comes from a few jobs (04 §4.8), so it may depend on the documents drawn.
- **Decision:** P and B1 at 8 GiB (no memory pressure) and 4 GiB (OOMs, where H1 was rejected) on two more traces, one run each. Command: `scripts/e1_traces.sh 0.275`, `/metrics` read every 5 s as in E1. Same load, number of jobs and generator settings as E1; seeds 14 and 15, the next after those in use. What a seed draws differs: 15 short and 5 long jobs (190 pages) for 14, 13 and 7 (266) for 15, against 11 and 9 (338) in E1. Not repeated: E2 and E3, whose limit to one trace is stated instead; B0, which is within one job of B1 at these budgets in E1.
- **Rule, written before the runs,** each budget on its own:
  1. *On-time part of H1 at 8 GiB, against B1* (B0 is not run). P leads on E1's trace by 4 jobs (11 against 7). Repeats of P differ by 3 jobs at most (E2), so a lead of 4 or more counts as more than noise; this is a rough line, since B1 ran twice in one cell only (3 GiB: 3 jobs on time, then 5) and planners with one part switched off spread by up to 5. If P leads by 4 or more on both new traces, this part is shown on three traces. If P leads on both, by less than 4 on one or both, it is reported as "ahead on three traces, by more than noise on n of them". If P does not lead on one of them, it is reported as depending on the trace, and rejected as a general statement.
  2. *At 4 GiB* H1 stays rejected as stated, whatever the new traces give. If P leads on both, that is reported as a consistent direction; if not, no direction is claimed.
  3. *Zero failures* is judged apart from 1 and 2. One job failed by P on a new trace, at either budget, rejects this part of H1. This is stricter than §4.2 of 04-experiments, which asks for a job that a baseline completes.
  4. *Always reported,* also where P is worse: goodput, failed jobs, short and long jobs on time.
  5. *Test.* Two-sided sign test over jobs, P against B1 (`schedocr-bench compare`), for the two new traces alone and for all three. An indication only: jobs of one trace share a queue and are not independent.
  6. *No repeats,* however close the result: an exception to §4.1 of 04-experiments, since repeating only the close cells would be a choice made after seeing them. A run that fails its memory or arrival check is run again (`RETRY_UNREPORTED=1` at that commit, `RERUN=unreported` since) and the first one that passes counts.
  7. *Disturbed runs.* The script (at `369ab73`, the commit of these runs; later code does it for every run, D-31) logs the CPU other programs use every 10 s (`results/e1_traces.cpu.log`). A run in which they used more than 2 of the 16 cores for over a minute in all, or less than 90 % of which was sampled, is moved aside (`.disturbed/`) and run again at once, by the script, from the log alone and not from results. Runs set aside, for this or under 6, count for nothing above; what they showed is mentioned. The log covers the Linux side only: that no Windows program was busy is not checked.
- **Consequences:** about 3 GPU hours, in a checkout of its own (a git worktree; `scripts/lib.sh` has each checkout run its own code), at the last commit before the web interface, so that work on the server goes on meanwhile without entering what is measured; each run records its commit. The product's code there differs from E1's, but not in what such a run does (the planner's cap update was simplified, with the same result).
- **Outcome** (04-experiments §4.8): rule 1, ahead on three traces, by more than noise on two of them (leads of 4, 3 and 8 jobs); rule 2, a consistent direction, H1 still rejected at 4 GiB; rule 3, no job failed by P. No run was disturbed (rule 7); one was run again under rule 6.

### D-28 · 2026-12-26 · Output quality scored from the saved pages

- **Context:** P's Markdown differs from B0's on more than half the pages (its batches are made up differently, 04 §4.8), and D-15 had left its quality open.
- **Decision:** score runs already made, from the Markdown they saved: B0, B1 and P at 12 GiB and P at 4 GiB, on the 308 distinct images of E1's trace, with OmniDocBench's evaluation (`scripts/quality.py`, 07-environment §7.1). No CDM, so formulas are compared by edit distance only.
- **Consequences:** the four agree to the third decimal (04-experiments §4.8); no GPU time.

### D-29 · 2026-12-26 · A web interface, served by the engine

- **Context:** the engine had an HTTP API and dashboards for operators, but nobody could use it without `curl`. The project is a system, not only a set of measurements.
- **Decision:** a web page on top of the API, served by `schedocr serve` itself: plain HTML, CSS and JavaScript modules, no framework, no build step, nothing loaded from other sites (KaTeX and the font, Be Vietnam Pro, are kept in the repository). It uses only what any client can. For it the API gained the list of recent jobs, page images, figures and a ZIP of the result; page documents now carry their figures, so the images the Markdown links to exist (also under `--out`).
- **Page images come from the server,** drawn by the code that draws them for the models, so the boxes fit (EXIF rotation, PDF resolution). So the uploads of done jobs are kept, up to a limit. They are drawn in processes of their own (`server/views.py`), started when first needed: drawing a PDF page holds Python's lock, for 0.1 s on a scanned page and seconds on a crowded one, and in the server's process the node loop would stand still meanwhile.
- **Documents are untrusted.** Their text enters the page only as text; tables are rebuilt from the few tags a table needs; a content security policy allows only the page's own scripts.
- **The Engine page and Grafana both stay.** Both read `/metrics`, and a few overview numbers are on both. The Engine page answers "what is it doing now": what waits at each step, which models each worker holds, the settings. It comes with the server and keeps nothing beyond its three-minute memory chart. Grafana (07-environment §7.3) answers "what happened, and why": history, percentiles, alerts, logs; it is a stack of its own to start. Charts of the past belong there, not on the Engine page.
- **Not done:** accounts, jobs that survive a restart, editing the text (01-scope §1.5).
- **Consequences:** the planner, the workers and the node loop are unchanged; assembly also encodes the figures. E0–E3 were measured before this.

### D-30 · 2026-12-26 · Limits around the planner, not a new planner

- **Context:** an independent review of the engine core found no error in what E0–E3 measured, but two gaps in the design. The preference for a resident model bounds the distance between deadlines, not the work that goes first (03-design §3.4), so all page images of a job can be in memory at once, and an urgent job can wait for all of a long one's work on a model. And a call that hangs in a library was noticed only once nothing else moved either.
- **Decision:** the planner stays as it was measured; the effects are bounded around it. A job is limited to 1000 megapixels at intake (one job, not all of them together: there is still no admission control, D-21). A hung assembly (120 s), batch (600 s) or model load (900 s) ends its own process, and the recovery from crashes does the rest (02-architecture §2.5).
- **Not done:** bounding the work the preference may put first. It is the better fix, and it changes every P run of E1–E3 (05-plan §5.5).
- **Consequences:** no measured run comes near any of the limits (the largest job had 320 megapixels), so the results stand.

### D-31 · 2026-12-26 · What had grown by addition is made whole

- **Context:** four independent reviews of the finished system found the planner, the split into processes and the measuring sound, and the edges patched: each fix had been added where the fault showed. Making a run again was spread over 200 lines of shell, with a rule per case; when one assembly process died, the pages of all of them failed, and a second mechanism found out which was to blame; the state of a worker was spread over five collections; time limits were defined in six modules although they depend on one another.
- **Decision:** one mechanism each. A run is made, kept or made again by `schedocr-bench attempt`; the CPU check of D-27 is part of every run (`cpu.json`). Calls that may crash or hang go through `processes.py`, one process per slot and one call at a time, so a process that ends takes down its own call only. A worker process has one record and one state. All time limits are in `timeouts.py`, with a test of how they relate. A block of a page has a role, and the web page knows roles, not the labels of one layout model.
- **PDFs are read in processes too.** The page views had got processes of their own because MuPDF holds Python's lock while it draws (D-29); the pages the engine itself needs had not, so one crowded page (half a minute, for tens of thousands of lines) held up the node loop and every request, and its time limit could not work. Images stay in threads, where OpenCV lets go of the lock: that is what E0–E3 measured, whose pages are all images.
- **The planner decides as before.** Only how it is written changed: old and new give the same commands, in the same order, over 999,867 recorded commands and events of random workloads with every combination of switches, OOMs and worker deaths; so E0–E3 need no rerun. The new scripts ask for exactly the 62 runs that were reported, each with the same command; being of other code, they count as stale for the scripts (04-experiments §4.7).
- **Consequences:** a page is no longer handed to an assembly process before that one is free, which costs it about the time to send an image, some 10 ms; not measured.

### D-32 · 2026-12-26 · A job id is used once

- **Context:** a client could send a job under the id of one that had failed, was forgotten, or was dropped by the store. Whoever still held something of the first (a result on its way, a page being assembled, a cached image, the client itself) could take the second for it. Each place had grown its own defence, and each review had found another.
- **Decision:** an id names one job for as long as the server runs; sending it again is refused (409), also after `DELETE`. An upload that was refused leaves its id free.
- **Consequences:** a client that retries a failed document needs a new id, or none (the server then gives one). The server keeps the ids it has seen, about 100 bytes each. After a restart ids start again, so the web page tells jobs, and the addresses of their images, apart by the time they came in as well, and `--out` takes a new folder each time.

## Open

- Every job a running server takes is accepted (no admission control, D-21): overload shows as late jobs, not refusals.

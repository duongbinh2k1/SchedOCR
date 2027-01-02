# 4. Experiments

## 4.1. Rules

- Every system in a comparison uses the same models, precision, GPU, trace, seed and budget.
- One run per configuration; E2 and E3 have three (D-24). A comparison whose gap is close to run-to-run noise is repeated and reported as mean and min–max.
- Every run goes through the product: a fresh `schedocr serve`, and an open-loop client that sends each job of the trace at its time over HTTP. Upload time counts against the deadline.
- `make check-budget` passes for every budget before an experiment uses it.
- A run is reported only if it passes the checks below, which never look at its result. A negative result is reported like any other.

| Check | Passes if | Recorded in |
|---|---|---|
| The GPU was free | processes used at most 1 GiB when the run started, the driver's reservation apart; a run waits up to 30 s for that, else breaks off | `memory.json` |
| Memory | the device's peak stayed within workers × (budget + 64 MiB) above where it started, and below its capacity − 512 MiB; sampled every 20 ms, with at least a quarter of the expected samples | `memory.json` |
| The load was offered | every job was accepted, and arrived within 50 ms of its time at p95 and 500 ms at most, by the server's `job_arrived` events (in E0's traces of 5 and 10 jobs the p95 is the slowest job) | `client.json` |
| The machine was undisturbed | other programs used more than 2 CPU cores for at most 60 s in all, and at least 90 % of the run was watched; under WSL2 this sees the Linux side only | `cpu.json` (since D-31; the runs of §4.8 have none) |
| It ended | `run_end` is in the event log, which is not cut short, and the server stopped cleanly | `events.jsonl` |

Each run gets a verdict: *reported*, *unreported* (it failed a check), *disturbed*, or *crashed* (it broke off). The last two say nothing about the system, so such a run is made again at once, up to 3 tries. `schedocr-bench report` prints only the reported runs and names the others with the reason.

A result directory holds:

- `config.json`: the configuration, the command line, the server's `/info`, package versions (`packages`) and the git commit, `dirty` if `src/`, `configs/` or `pyproject.toml` differ from it; `profile.yaml`: the profile used;
- `events.jsonl`: every decision and outcome (03-design §3.13), from which `metrics.json` and every reported number are computed;
- `documents.jsonl`, `pages/<job>/*.md`, `imgs/<page index>/`: what was read;
- `client.jsonl`, `client.json`: every send, and their summary;
- `memory.json`, `cpu.json`, `verdict.json`: the checks;
- `server.log`, `nvidia-smi.before.txt`, `nvidia-smi.after.txt`.

**Commits.** The runs of §4.8 are at commit `212e48b`, and those of E1 on two more traces at `4328b30`. The repository's history was rewritten on 2026-12-27 to change commit messages only, so the runs' own `config.json` name these commits by their earlier ids, `3aa96b9` and `369ab73`, with identical content. The runs at `212e48b` were made before `packages` was recorded; they used the versions in `constraints.txt` (07-environment §7.1).

## 4.2. Hypotheses

| ID | Hypothesis | Rejected if |
|---|---|---|
| H1 | Under a fixed budget, the full single-worker planner (EDF + memory-aware batching + lookahead residency + OOM recovery) has a higher on-time rate than all-resident serving (B0) and fixed-batch LRU (B1), with zero failed jobs down to 4 GiB | Differences are within run-to-run noise, or it fails jobs that a baseline completes |
| H2 | With the same total VRAM, two 4 GiB workers sharing every kind beat one 8 GiB worker above one worker's capacity, in on-time rate and throughput | One worker is as good, within noise |

## 4.3. Systems compared

| Name | Description |
|---|---|
| B0 | All models loaded up front and never evicted (the server refuses to start if they do not fit), FIFO, fixed batches, which may span pages |
| B1 | LRU residency on demand, FIFO, fixed batches |
| P | Full planner, one worker: EDF, memory-aware batching, lookahead, OOM recovery |
| P×n shared / fixed | n workers; every kind on all / the autoregressive kinds (formula, table) on one worker, the rest on the others |

## 4.4. Workloads

- **Data:** OmniDocBench v1.6 (1651 pages, ten document sources), pinned revision (`scripts/fetch_dataset.py`).
- **Traces** (`schedocr-bench trace`): jobs of 1–46 pages, 70 % of them short (1–2 pages), the rest 20–46 pages. Arrivals are open-loop Poisson, scaled so that a trace offers exactly the given load in pages per second (all pages / last arrival; D-17). The seed is fixed per trace.
- **Mix:** every trace draws from all 1651 pages (mixed). A formula-heavy mix (`--mix formula`: ≥ 3 displayed formulas per page, 222 pages) exists but no experiment uses it (D-16).
- **Capacity:** pages/s of P at 4 GiB with every job of a mixed trace queued at once (E0). Every load below is a multiple of it.

## 4.5. Metrics

| Metric | Definition |
|---|---|
| On-time rate | Jobs finished before deadline / jobs submitted (failed jobs count as late) |
| Goodput | Pages/s of jobs finished on time |
| Throughput | Pages/s finished, from the first arrival to the last job ending; includes pages of a job that failed later |
| Latency | Page p50/p95/p99; the slowest short job (≤ 2 pages; "short p95" in the reports, the same thing with 11–17 short jobs); long-job seconds per page |
| Memory | Device peak against workers × budget; allocator high-water mark per worker during batches (model loads not included); OOMs of batches and of model loads; failed jobs |
| Model churn | Loads and evictions per run (evictions in `metrics.json` only) |

## 4.6. Experiment list

| ID | Question | Systems | Variable |
|---|---|---|---|
| E0 | Precondition | P | Budget check, smoke run, capacity |
| E1 | Q1 | B0, B1, P | Budget 12, 8, 6, 4, 3, 2.5 GiB (12 GiB is about the most a 16 GiB card leaves one worker), mixed trace at 0.8× capacity; then P and B1 at 8 and 4 GiB again on two more traces (D-27) |
| E2 | Q1 | P | Ablation at 4 GiB, and again at 3 GiB, where P evicts often (D-26): remove EDF (with its preference for a resident model, 03-design §3.4) / memory-aware batching / lookahead / OOM recovery one at a time; mixed trace at 0.8× capacity; three repeats |
| E3 | Q2 | P×1; P×n shared, fixed | Mixed trace at 1.5× the E0 capacity (that of a 4 GiB worker): 8 GiB as 1×8 and 2×4 (shared, fixed); then 3×4 fixed; three repeats |

What these can and cannot show:

- **B0 against B1 does not measure residency.** The five models' weights are 1.1 GiB in all, so every E1 budget holds them and B1 never evicted. Memory pressure comes from activations, and only P evicts to make room for them.
- **Lookahead against LRU matters only where P evicts.** In E1, P evicted 146, 37 and 8 times at 2.5, 3 and 4 GiB and never above. On the E2 trace it evicted 5, 0 and 8 times over three repeats at 4 GiB, so E2 was run again at 3 GiB (35–62 evictions per run).
- **Whether an input runs out of memory can depend on what ran before,** through the allocator's cached and fragmented blocks. At 4 GiB the full planner had 0–6 single-input text detection OOMs per run and the cell without recovery none; at 3 GiB that cell had 17 in every repeat. OOM events do not name the input, so only the counts can be compared. Basic OOM handling fails the job on such an OOM, so part of the failures of B0, B1 and E2 without recovery comes from that history.
- **Text detection learns no activation scale from its OOMs** (03-design §3.15): P had 68 single-input OOMs at 2.5 GiB in E1 and 28 at 3 GiB.
- **Some runs come close to the memory check's 64 MiB tolerance:** the reported B0 runs at 2.5–4 GiB end 12–24 MiB below it, P at 2.5 GiB 36 MiB below. The first B0 run at 4 GiB and the first B1 run at 3 GiB went over it by 8 and 2 MiB, with allocator high-water marks (3806 and 2791 MiB) within budget, and were run again.

## 4.7. Running them

One script per experiment: `scripts/e0.sh` … `scripts/e3.sh`, and `scripts/e1_traces.sh` for E1 on two more traces (D-27). E0 comes first and prints the capacity that the others take as an argument; `scripts/e2.sh capacity 4 3` runs E2 at both budgets. Results go to `results/runs/<experiment>/<configuration>_r<k>`, the summary to `results/<experiment>.txt`.

A script calls `schedocr-bench attempt` for each run:

- A finished run is not made again, so a script that stopped is simply started again.
- A run made by another command or other code (`src/`, `configs/` or `pyproject.toml` differ) stops the script. `RERUN=stale` makes such runs again, `RERUN=unreported` the unreported ones, `RERUN="unreported stale"` both.
- Before each run it waits for another script's run to end, and then for two quiet minutes.
- A run that gives way to another moves to `results/runs/<experiment>/.<why>/<run>.<time>`; nothing is deleted.
- The script also stops on uncommitted changes to the code, on a stored trace that differs from what the generator makes now, and after three tries in a row that broke off or were disturbed. To change code meanwhile, run the experiment from a checkout of its own (`git worktree`).

From the environment:

- `DRY=1` prints what would be done.
- `REPEATS=n` (E1–E3) runs each configuration n times, repeat by repeat, so that drift spreads over all of them.
- `PORT=8000` has every run's server listen where `make monitoring` looks. Prometheus then reads `/metrics` every 5 s in addition to the bench, so compare latencies only between runs with the same `PORT`. The runs at `212e48b` used `PORT=8000` before the bench read `/metrics`, those at `4328b30` no `PORT`: one reader each.

Today's scripts take the runs of §4.8 for other code, and `RERUN=stale` would make all of them again, some 40 GPU hours. `schedocr-bench report results/runs/e1/*_r*/` prints a summary again.

## 4.8. Results

All runs are clean, at the commits of §4.1, with 20 jobs per trace except in E0. Raw summaries are in `results/e<k>.txt`. The planner still takes the same decisions (D-31); assembly now also encodes a page's figures, on the CPU (D-29).

No run broke off and no worker died. Two E1 runs failed their memory check and were run again (§4.6); the first runs are kept under `results/runs/e1/.unreported/`. B0 at 4 GiB had the same outcome both times (6 jobs on time, 3 failed). B1 at 3 GiB did better in the reported run (5 on time, 15 failed) than in the first (3 and 16).

**Capacity (E0):** 0.275 pages/s, from one burst of 10 jobs (133 pages). Earlier code gave 0.296–0.303 (not kept in `results/`); this run had more single-input OOMs in text detection, each costing an eviction and a reload (10 loads against 5 or 6). The capacity only sets the offered loads, 0.22 pages/s for E1 and E2 and 0.4125 for E3, the same for every system.

**Smoke run (E0):** five one-page jobs in 24 s, about 0.2 pages/s. Every job finished, after 38–43 s, and none within its 15 s.

### E1: budget sweep (H1)

On-time rate, one run per cell; failed jobs in brackets. The trace has 11 short and 9 long jobs (338 pages).

| Budget | B0 | B1 | P |
|---|---|---|---|
| 12 GiB | 0.35 | 0.35 | 0.60 |
| 8 GiB | 0.35 | 0.35 | 0.55 |
| 6 GiB | 0.35 | 0.35 | 0.55 |
| 4 GiB | 0.30 (3) | 0.35 (3) | 0.45 |
| 3 GiB | 0.00 (20) | 0.25 (15) | 0.30 |
| 2.5 GiB | 0.00 (20) | 0.10 (18) | 0.35 |

**On time.** From 6 GiB up, P finishes 11–12 jobs on time against 7 for either baseline. The gain is in short jobs: 0.64–0.73 of them on time against 0.36, the slowest after 97–106 s against 355–367 s. Long jobs are on time about as often (0.33–0.44 against 0.33). P still misses the goal of 01-scope §1.2: at 0.8× the capacity it is late for 8–11 of the 20 jobs at 4 GiB and above.

**Failures.** From 4 GiB down the baselines fail jobs and P fails none. P pays in latency: 11, 33 and 73 OOMs and 13, 42 and 151 loads at 4, 3 and 2.5 GiB, and a page p95 of 1001 s at 2.5 GiB against 290–299 s at 6 GiB and above. Its one job more at 2.5 GiB than at 3 GiB is within the noise E2 shows.

**Throughput** stays below the offered 0.22 pages/s for every system (0.18–0.19 from 6 GiB up), because the last cluster of long jobs is worked off after the last arrival.

**Goodput** is less favourable to P. It leads at 12 and 8 GiB (0.089 and 0.088 pages/s against 0.062–0.063), is about level at 6 GiB (0.066 against 0.062), and is behind at 4 GiB (0.043 against 0.067 and 0.072). There it gains short jobs, which hold few pages, and has 2 of the 9 long jobs on time against 3.

**Significance.** The gain rests on few jobs of one trace, and is suggestive but not significant against B1 at any budget. At 12 GiB P is on time and B1 late for six jobs, the reverse for one (two-sided sign test, p = 0.125); at 8 and 6 GiB five against one (p = 0.22), at 2.5 GiB five against none (p = 0.06). Against B0, which fails every job at 3 and 2.5 GiB, p = 0.03 and 0.016. E2 and E3 also replay one trace each, so their repeats measure only the system's noise.

**Deadlines.**

- One long job pays for the gain: a 40-page job takes 263–288 s with P at 4–12 GiB against 126–140 s with B1, and misses its deadline with P only. At 12 GiB the other 8 long jobs finish sooner with P.
- A one-page job with heavy formulas takes 24–29 s with P at 4–12 GiB and cannot meet its 15 s deadline.
- Why short jobs are still late with P at 8 GiB, over the three traces of E1 (nine of 39): five were held up by formula batches of 6–30 s, their own or another job's; three waited for a long job that was already past its deadline, which EDF goes on serving first (a one-page job waited 103 s, 86 of them for one of 43 pages); one arrived while the models were loaded for the first time. The preference for a resident model plays no part there, since nothing is evicted.
- The ranking at 12 GiB does not hinge on the 5 s per page. Recounting the runs at 12 GiB with other allowances (latencies as measured, although EDF would order differently), P against B1 has 9 against 4 jobs on time at 2.5 s, 12 against 7 at 5 s, 17 against 13 at 10 s and 19 against 14 at 20 s.

**Output.** The Markdown differs between systems, its quality does not.

- At 12 GiB, B1's Markdown equals B0's on 331 of 338 pages, P's on 146. Over the 192 differing pages the mean similarity over words (`difflib` ratio, `autojunk` off) is 0.93 (median 0.95), below 0.8 on 7. Two repeats of P (E2, 235 pages) agree on 193–199 pages at 4 GiB and 136–171 at 3 GiB. The likely cause is batch composition, since padding changes a recognizer's input; this was not tested.
- With OmniDocBench's own evaluation (D-28) on the 308 distinct images, B0, B1 and P at 12 GiB and P at 4 GiB agree to the third decimal: normalized edit distance (lower is better) 0.0943–0.0944 for text, 0.1940–0.1941 for formulas, 0.1811–0.1812 for reading order; TEDS 79.90–79.92 for tables. This is not a benchmark result, as the trace holds a sample of the dataset.

**H1 on this trace is rejected as stated at 4 and 3 GiB.** Its zero-failures part holds at every budget. Its on-time part is less certain:

- P leads the better baseline by 4–5 of 20 jobs at 6–12 GiB, by 5 at 2.5 GiB, and by 2 and 1 at 4 and 3 GiB. Three repeats of P (E2) differ by up to 3 jobs, so only the leads of 4–5 are outside its own spread.
- The noise is only partly known. P without OOM recovery spreads by 5 at 4 GiB (9, 14 and 9 jobs), nothing was repeated at 2.5 GiB, and only two baseline cells ran twice, one of them 2 jobs apart.
- The lead is likely more than noise, but this trace alone does not show it.

### E1 on two more traces: does the gain depend on the documents?

P and B1 again at 8 and 4 GiB, one run per cell, on two traces drawn with other seeds at the same settings. What would count as what was written down before the runs (D-27). Jobs on time of 20, failed jobs in brackets; goodput in pages/s:

| Budget | Trace (short + long jobs, pages) | On time: B1 | P | Short jobs on time: B1 | P | Long: B1 | P | Goodput: B1 | P |
|---|---|---|---|---|---|---|---|---|---|
| 8 GiB | E1's (11 + 9, 338) | 7 | 11 | 4 | 7 | 3 | 4 | 0.063 | 0.088 |
| 8 GiB | seed 14 (15 + 5, 190) | 13 | 16 | 9 | 12 | 4 | 4 | 0.165 | 0.159 |
| 8 GiB | seed 15 (13 + 7, 266) | 9 | 17 | 3 | 11 | 6 | 6 | 0.181 | 0.192 |
| 4 GiB | E1's | 7 (3) | 9 | 4 | 7 | 3 | 2 | 0.072 | 0.043 |
| 4 GiB | seed 14 | 12 (7) | 16 | 12 | 12 | 0 | 4 | 0.019 | 0.158 |
| 4 GiB | seed 15 | 7 | 16 | 3 | 11 | 4 | 5 | 0.123 | 0.166 |

- **At 8 GiB P is ahead on three traces, by more than noise on two of them:** by 4, 3 and 8 jobs, where 4 is the line set beforehand. The gain does not hang on E1's documents, but its size does. On the new traces twelve jobs are on time with P only and one with B1 only (two-sided sign test, p = 0.003); on all three 17 against 2 (p = 0.001). The test is an indication only, since jobs of one trace share a queue.
- **At 4 GiB the direction is the same on both new traces.** Fifteen jobs are on time with P only, two with B1 only (p = 0.002); on all three traces 18 against 3 (p = 0.001). H1 stays rejected at 4 GiB as stated: these traces were not to change that.
- **P failed no job on either trace, at either budget.** At 4 GiB B1 failed 7 of 20 on seed 14, all five long documents among them (171 of the 190 pages), and none on seed 15.
- **The gain again comes from short documents that arrive while a long one is being read.** At 8 GiB on seed 15, eight documents of one or two pages took 1–14 s with P and 31–207 s with B1, against limits of 15 and 20 s. Long documents come out even at 8 GiB on both new traces (4 of 5 and 6 of 7). The exception is seed 14 at 4 GiB: all six documents that only P has on time, four of them long, are ones that B1 failed.
- **P pays for it where a long document waits.** On seed 14 at 8 GiB a 38-page document took 255 s instead of 167 s and missed its 200 s, so P has slightly less goodput and a higher page p95 (241 s against 213 s). At 4 GiB two one-page documents took 29 and 34 s with P and 2–3 s with B1, which had given up most of the work by then.
- **The share on time depends more on the trace than on having 8 or 4 GiB,** for both systems, so it describes a workload. What carries over is which system has more documents on time. By goodput P is ahead in four of the six cells.
- **One run was set aside.** B1 at 8 GiB on seed 15 first failed the arrival check (56 ms late at p95, where 50 are allowed) and was run again under rule 6 of D-27. The cause is not known; tests of other code ran on one core meanwhile, but other programs used no more CPU than in a run that passed. It had 8 documents on time, the reported run 9.

### E2: ablation at 4 and 3 GiB

Mean (min–max) over three repeats, on another trace than E1 (seed 12: 14 short and 6 long jobs, 235 pages). `results/e2.txt` holds both budgets, 30 runs.

| Variant | Budget | On time | Short jobs on time | Slowest short job s | Failed | OOMs | Loads |
|---|---|---|---|---|---|---|---|
| P | 4 GiB | 0.73 (0.70–0.75) | 0.83 | 179 | 0 | 7 (3–10) | 9 |
| without EDF | 4 GiB | 0.25 (0.20–0.30) | 0.14 | 450 | 0 | 4 | 5 |
| without memory-aware batching | 4 GiB | 0.57 (0.45–0.65) | 0.69 | 336 | 0 | 211 (129–267) | 16 |
| without lookahead | 4 GiB | 0.72 (0.70–0.75) | 0.76 | 172 | 0 | 7 (3–9) | 8 |
| without OOM recovery | 4 GiB | 0.53 (0.45–0.70) | 0.62 | 283 | 0 | 3 | 5 |
| P | 3 GiB | 0.43 (0.35–0.50) | 0.55 | 357 | 0 | 38 (31–49) | 50 |
| without EDF | 3 GiB | 0.13 (0.10–0.15) | 0.12 | 940 | 0 | 112 | 141 |
| without memory-aware batching | 3 GiB | 0.27 (0.20–0.30) | 0.31 | 531 | 1 in one run | 463 (353–581) | 102 |
| without lookahead | 3 GiB | 0.50 (0.40–0.60) | 0.60 | 291 | 0 | 33 (23–42) | 46 |
| without OOM recovery | 3 GiB | 0.10 (0.05–0.15) | 0.14 | 20 | 17 | 17 | 6 |

- **EDF carries most of the gain at both budgets.** Without it short jobs wait behind long ones, and at 3 GiB models are switched more often. Part of this may come from the preference for a resident model, which is switched off with it and which can also cost P (03-design §3.15).
- **Memory-aware batching helps, but this cell mixes two effects.** Without it the on-time rate falls by 0.17 at both budgets, with ranges that do not overlap, and OOMs multiply. The cell combines fixed batches with the recovery policy, whose cap grows again after each success, so formula batches climb (3, 4, 5, 6, for example) and run out again. B1, with fixed batches and basic OOM handling, had 5 OOMs at 4 GiB (on E1's trace). The effect of fixed batches alone was not measured.
- **OOM recovery decides at 3 GiB.** Without it 17 single-input text detection OOMs fail 17 of 20 jobs in every repeat. The slowest short job is quick there only because latencies count finished jobs, as in the baselines' rows with failed jobs in E1.
- **At 4 GiB no job fails without recovery,** but a batch OOM halves the model's cap for the rest of the run. Formula batches fell to one input in two repeats (774–784 s of compute against 511–518 s; 0.45 on time) but not in the third (0.70 on time, and the best goodput of any 4 GiB run, 0.117). Text recognition was faster with batches of 11 inputs on average than with 27 (144–145 s against 171–177 s for the same lines), so the largest batch is not the best one for that model.
- **Lookahead shows no gain, a negative result for this mechanism.** At 3 GiB, where P evicts 35–62 times a run, LRU has 0.50 (0.40–0.60) on time against 0.43 (0.35–0.50), with similar evictions (28–52), OOMs and loads. Mean goodput is higher with LRU at both budgets: 0.108 (0.094–0.115) against 0.094 (0.093–0.094) at 4 GiB, 0.047 (0.029–0.058) against 0.031 (0.028–0.034) at 3 GiB. All these ranges touch or overlap. On this trace, choosing the victim by next use does no better than by last use, and may do worse.

### E3: workers on one GPU (H2)

Mixed trace at 1.5× the E0 capacity (0.4125 pages/s; seed 13: 17 short and 3 long jobs, 146 pages); mean (min–max) over three repeats. No job failed and every long job was on time. For the 8 GiB worker the load is only slightly above capacity: its batches take 359–368 s for the 146 pages, about 0.40 pages/s if it never waited.

| Layout | On time | Short jobs on time | Goodput pages/s | Throughput pages/s | Slowest short job s | OOMs | Loads |
|---|---|---|---|---|---|---|---|
| 1×8 GiB | 0.80 (0.75–0.90) | 0.77 | 0.315 (0.308–0.322) | 0.330 (0.326–0.332) | 39 | 0 | 5 |
| 2×4 GiB shared | 0.88 (0.85–0.90) | 0.86 | 0.341 (0.339–0.344) | 0.349 (0.347–0.351) | 45 | 4–8 | 10–15 |
| 2×4 GiB fixed | 0.80 (0.75–0.85) | 0.77 | 0.321 (0.318–0.325) | 0.339 (0.339–0.339) | 53 | 2 | 5 |
| 3×4 GiB fixed | 0.80 (0.75–0.85) | 0.77 | 0.323 (0.321–0.325) | 0.339 (0.339–0.339) | 44 | 2–4 | 8 |

- **H2 is rejected as stated:** on the on-time rate one worker is as good within noise (16 jobs on average against 17.7 for two shared workers, ranges that overlap). Its throughput part holds: two 4 GiB workers sharing every kind give +6 % throughput and +8 % goodput over one 8 GiB worker, with ranges that do not overlap.
- Sharing costs reloads, since each worker loads every model and OOM recovery evicts to make room (1, 5 and 0 evictions in the three runs). They cost less than the parallel batches gain.
- Fixed placement does not help over sharing. Both fixed layouts finish at the same rate in every run (0.339 pages/s to three decimals), because the worker with formula and table is the bottleneck. A third worker (12 GiB in all, not 8) adds neither throughput nor jobs on time, though a page's median latency falls (17.9–19.1 s against 26.0–26.7 s). D-19 found the same bottleneck with automatic placement.

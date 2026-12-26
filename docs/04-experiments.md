# 4. Experiments

## 4.1. Rules

- Same models, precision, GPU, trace, seed and budget across every system in a comparison.
- One run per configuration by default (E2 and E3: three, D-24). A comparison whose gap is close to run-to-run noise is repeated (`REPEATS=n`) and reported as mean and min–max, as `schedocr-bench report` prints them (a repeat where a field has no value, such as no short job done, is left out of it, and the report says "of k").
- Every run goes through the product as a user would: the bench starts a fresh `schedocr serve` with the run's configuration, waits until it is ready (workers and assembly warmed up), and an open-loop client sends each trace job at its time over HTTP, whatever the server is doing. A job's arrival is stamped by the server when its request comes in, so upload time counts against its deadline.
- `make check-budget` passes for every budget before an experiment uses it.
- A run is reported only if it passes every check below. The checks look at how the run was made, never at its result.

| Check | Passes if | Recorded in |
|---|---|---|
| The GPU was free | processes used at most 1 GiB of it when the run started (as `env-check` reads it, the driver's reservation apart; more would loosen the memory check). A run waits up to 30 s for that, else breaks off | `memory.json` |
| Memory | the device's peak stayed within workers × (budget + 64 MiB) above where it started, and below its capacity − 512 MiB. The device was sampled every 20 ms, with at least a quarter of the samples that makes. On WSL2 the reading is for the whole device, so the check is on the sum | `memory.json` |
| The load was offered | every job was accepted, and arrived when the trace says: lag, early or late, p95 ≤ 50 ms and none over 500 ms, from the server's `job_arrived` events against the client's start on the same clock. (With about 20 jobs a p99 would be the slowest job, and one hiccup would discard the run; E0's traces of 5 and 10 jobs keep the slowest job as their p95.) | `client.json` |
| The machine was undisturbed | other programs used more than 2 CPU cores for at most 60 s in all, and at least 90 % of the run was watched. Under WSL2 this sees the Linux side only | `cpu.json` (since D-31; the runs of §4.8 have none) |
| It ended | `run_end` is in the event log, which is not cut short, and the server stopped cleanly | `events.jsonl` |

- Every run that started gets a `verdict.json`, and has one of four outcomes: *reported*, *unreported* (it failed a check), *disturbed*, or *crashed* (it broke off, or left no verdict). The last two say nothing about the system measured, so such a run is made again at once, up to 3 tries. `schedocr-bench report` leaves out all but the reported ones, and names them with the reason.
- A stored trace must be byte for byte what the generator makes now, or the script stops.
- A result directory (`rundir.py` has the names) holds:

| File | What |
|---|---|
| `config.json` | the resolved configuration, the trace's header, the command line, the server's `/info`, the versions of Paddle, PaddleOCR, PaddleX, NumPy and OpenCV (`packages`), and the git commit; `dirty` if `src/`, `configs/` or `pyproject.toml` differ from it or hold new files |
| `profile.yaml` | a copy of the profile used |
| `events.jsonl` | every decision and outcome (03-design §3.13); every reported number is computed from it |
| `documents.jsonl`, `pages/<job>/*.md` | what was read, with the figures under `imgs/<page index>/` |
| `client.jsonl`, `client.json` | every send, and their summary |
| `memory.json`, `cpu.json`, `verdict.json` | the checks |
| `server.log`, `nvidia-smi.before.txt`, `nvidia-smi.after.txt` | for looking into a run |
| `metrics.json` | the metrics of §4.5, written by `schedocr-bench report` |

  The runs of §4.8 at `3aa96b9` were made before `packages` was recorded; they used the versions pinned in `constraints.txt` (07-environment §7.1). Runs can be logged to MLflow afterwards (`make mlflow-log`).
- A negative result is a result: report it with the same care.

## 4.2. Hypotheses

| ID | Hypothesis | Rejected if |
|---|---|---|
| H1 | Under a fixed budget, the full single-worker planner (EDF + memory-aware batching + lookahead residency + OOM recovery) has a higher on-time rate than all-resident serving (B0) and fixed-batch LRU (B1), with zero failed jobs down to 4 GiB | Differences are within run-to-run noise, or it fails jobs that a baseline completes |
| H2 | With the same total VRAM, two 4 GiB workers sharing every kind beat one 8 GiB worker above one worker's capacity, in on-time rate and throughput | One worker is as good, within noise |

## 4.3. Systems compared

| Name | Description |
|---|---|
| B0 | All models loaded up front and never evicted; tasks in arrival order (FIFO), fixed batches (a batch may span pages). Meant for budgets that hold every model: a server whose models do not all fit refuses to start |
| B1 | LRU residency on demand, FIFO, fixed batches |
| P | Full planner, one worker (EDF, memory-aware, lookahead, OOM recovery) |
| P×n shared / fixed | n workers; every kind on all / the autoregressive kinds (formula, table) on one worker, the rest on the others |

## 4.4. Workloads

- **Data:** OmniDocBench v1.6 (1651 pages, ten document sources), pinned dataset revision (`scripts/fetch_dataset.py`).
- **Traces:** jobs of 1–46 pages drawn from the dataset (70 % short jobs of 1–2 pages, the rest 20–46 pages), open-loop Poisson arrivals at a given offered load in pages per second, the arrival times scaled so that a trace offers exactly that load (all pages / last arrival; D-17); fixed seed per trace (`schedocr-bench trace`, `schedocr_bench/trace.py`).
- **Mix:** every trace draws from all 1651 pages (mixed). A formula-heavy mix (≥ 3 displayed formulas per page: 222 pages) exists in `schedocr-bench trace --mix formula` but no experiment uses it (D-16).
- **Capacity:** pages/s of P at 4 GiB with every job queued at once (a burst trace), on the mixed mix (E0). Every load below is a multiple of it.

## 4.5. Metrics

| Metric | Definition |
|---|---|
| On-time rate | Jobs finished before deadline / jobs submitted (failed jobs count as late) |
| Goodput | Pages/s of jobs finished on time |
| Throughput | Pages/s finished (every page done, also pages of a job that failed later), from the first arrival to the last job ending |
| Latency | Page p50/p95/p99; the slowest short job (≤ 2 pages; the reports call it short p95, by nearest rank, which with 11–17 short jobs is the slowest one); long-job seconds per page |
| Memory | Device peak sampled every 20 ms through the run vs. workers × budget, allocator high-water mark per worker during batches (it is reset as each batch starts, so the peaks of model loads are not in it; resident weights are; `memory.json`); OOM count (batches and model loads, apart); failed jobs |
| Model churn | Loads and evictions per run (`report` shows loads; every metric is in `metrics.json`) |

## 4.6. Experiment list

| ID | Question | Systems | Variable |
|---|---|---|---|
| E0 | Precondition | P | Budget check, smoke run, capacity; every load below is chosen from it |
| E1 | Q1 | B0, B1, P | Budget 12, 8, 6, 4, 3, 2.5 GiB (12 GiB is about the most a 16 GiB card leaves one worker), mixed trace at 0.8× capacity; then P and B1 at 8 and 4 GiB again on two more traces (D-27) |
| E2 | Q1 | P | Ablation at 4 GiB, and again at 3 GiB, where P evicts often (D-26): remove EDF (with its preference for a resident model, §3.4 of 03-design) / memory-aware batching / lookahead / OOM recovery one at a time; mixed trace at 0.8× capacity; three repeats |
| E3 | Q2 | P×1; P×n shared, fixed | Mixed trace at 1.5× the E0 capacity (that of a 4 GiB worker): 8 GiB as 1×8 and 2×4 (shared, fixed); then 3×4 fixed; three repeats |

What these can and cannot show:

- The five models' weights are 1.1 GiB in all, so every E1 budget holds them all: B1's LRU never evicts (no B1 run did), and B0 and B1 differ only in when models load. Memory pressure here comes from activations, and only P evicts to make room for them, so B0 against B1 does not measure residency policies, and differences between them come from batching and OOM behaviour.
- Lookahead against LRU matters only where P evicts. In E1, P evicted 146, 37 and 8 times at 2.5, 3 and 4 GiB and never above; on the E2 trace at 4 GiB the full planner evicted 5, 0 and 8 times over three repeats, too few for residency to matter, so E2 was run again at 3 GiB (35–62 evictions per run).
- Whether one input runs out of memory can depend on what ran before (the allocator's cached and fragmented blocks, shaped by the policy), not only on the free memory; OOM events do not name the input, so these runs cannot show it for a given input, only that the counts differ by policy. At 4 GiB the full planner had 0–6 single-input text detection OOMs per run and the cell without recovery none; at 3 GiB the cell without recovery had 17 in every repeat. Basic OOM handling (B0, B1, E2 without recovery) fails the job on such an OOM, so part of their failures comes from that history, not from the input alone.
- A model that runs one input at a time (text detection) learns no activation scale from its OOMs, only per-input floors: the next large page is underestimated again (03-design §3.15; P had 68 such OOMs at 2.5 GiB in E1, 28 at 3 GiB).
- The memory check is on the whole device, so memory outside the allocator (CUDA context, cuDNN workspaces) counts. Some runs come close to the 64 MiB tolerance (the reported B0 runs at 2.5–4 GiB end 12–24 MiB below it, P at 2.5 GiB 36 MiB below): the first B0 run at 4 GiB and the first B1 run at 3 GiB went over it by 8 and 2 MiB (allocator high-water marks during batches 3806 and 2791 MiB, within their budgets), were left out and run again (§4.8).

## 4.7. Running them

One script per experiment, `scripts/e0.sh` … `scripts/e3.sh`, and `scripts/e1_traces.sh` for E1 on two more traces (D-27). A script says what to run: its traces, budgets and configurations. How one run is made, kept or made again is in `schedocr-bench attempt`, which each script calls for each run:

- a run that is there already, finished, is not made again;
- one made by other code or another command stops the script: `RERUN=stale` makes such runs again. Other code is a commit that differs in `src/`, `configs/` or `pyproject.toml` (`provenance.CODE`), or uncommitted changes to those; documents change nothing. To go on with an experiment while the code changes, run it from a checkout of its own (`git worktree`; it may share the environment, `scripts/lib.sh` has it run its own code);
- `RERUN=unreported` makes again the runs that ended without being reported (`RERUN="unreported stale"`: both);
- before each run it waits until the machine has been quiet for two minutes, and first for the run another script is making, if any (a script started while a run holds the GPU stops at its budget check);
- nothing is deleted: a run that gives way to another moves to `results/runs/<experiment>/.<why>/<run>.<time>`, so why it was left out can still be checked;
- it refuses to start a run while the code has uncommitted changes, and it stops the script when three tries in a row broke off or were disturbed: the cause will not go away by itself.

The runs of §4.8 were made at `3aa96b9`. The scripts ask for the same runs still, but from later code they stop at the first (*other code*), and `RERUN=stale` would make all of them again, some 40 GPU hours. To print their summary again, use the report alone: `schedocr-bench report results/runs/e1/*_r*/`.

So a script that stopped, or was stopped with Ctrl-C (which kills the run's server; that run is made again), is simply started again. Results go to `results/runs/<experiment>/<configuration>_r<k>`, the summary to `results/<experiment>.txt`. From the environment:

- `DRY=1` prints what would be done;
- `REPEATS=n` (E1–E3) runs each configuration n times, repeat by repeat, so drift spreads over all of them. By default E0 and E1 run once, E2 and E3 three times;
- `PORT=8000` has every run's server listen where `make monitoring` looks. The bench reads `/metrics` every 5 s in every run, as a server in use would be watched, and Prometheus then does so as well, which costs the server a little more CPU: compare latencies only between runs made with the same `PORT` (`port` in `config.json`). The runs of §4.8 at `3aa96b9` were made with `PORT=8000` before the bench read them too, so they had one reader, as a run without `PORT` has now; those of E1 on two more traces were made without `PORT` and had one reader as well, the bench.

E0 prints the capacity that the others take as an argument. `scripts/e2.sh` takes several budgets in one call (`scripts/e2.sh capacity 4 3`), so `results/e2.txt` reports them all.

Order: E0 first, then E1 … E3 in any order.

## 4.8. Results

Every run below, but for E1's on two more traces (which say so), is at commit `3aa96b9`, clean (later commits change nothing in how these runs were scheduled: no worker died in any of them, and the planner's cap update was simplified without changing its result; the web interface (D-29) came after them, and since then assembly also encodes a page's figures, on the CPU; restructured since, the planner still takes the same decisions, D-31), with `PORT=8000` (scraped by Prometheus every 5 s throughout), and has 20 jobs except E0's; raw summaries in `results/e<k>.txt`. No run broke off. Two E1 runs failed their memory check and were run again on the same commit and trace; the reruns are the ones reported, the first runs are kept under `results/runs/e1/.unreported/` (§4.6). They do not favour P either: B0 at 4 GiB had the same outcome both times (6 jobs on time, 3 failed), and B1 at 3 GiB did better in the run reported (5 on time, 15 failed) than in the first (3 and 16).

Capacity (E0): 0.275 pages/s for P at 4 GiB on the mixed mix, from one burst of 10 jobs (133 pages). Earlier measurements on older code (not kept in `results/`) gave 0.296–0.303; this run had more single-input OOMs in text detection, each costing an eviction and a reload (10 loads where earlier runs had 5 or 6). In the smoke run (five one-page jobs in 24 s, about 0.2 pages/s) every job finished, after 38–43 s, and none within its 15 s. The capacity only sets the offered loads below (0.22 pages/s for E1 and E2, 0.4125 for E3), the same for every system compared.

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

- Measured against the goal (01-scope §1.2), P is better than the baselines, not good enough to keep every deadline: at 0.8× the capacity it is still late for 8–11 of the 20 jobs at 4 GiB and above.
- From 6 GiB up, P finishes 11–12 jobs on time against 7 for either baseline. The gain is in short jobs (0.64–0.73 on time against 0.36; the slowest one takes 97–106 s against 355–367 s); long jobs are on time at about the same rate (0.33–0.44 against 0.33).
- At 4 GiB and below the baselines fail jobs (3 at 4 GiB, 15–20 below); P fails none down to 2.5 GiB. It keeps going through OOM recovery and reloads, at a cost in latency: 11, 33 and 73 OOMs and 13, 42 and 151 loads at 4, 3 and 2.5 GiB, and page p95 rising from 290–299 s at 6 GiB and above to 1001 s at 2.5 GiB. Its on-time rate at 2.5 GiB (7 jobs) above 3 GiB (6) is one job, within the noise E2 shows.
- Throughput stays below the offered 0.22 pages/s for every system (0.18–0.19 from 6 GiB up): long jobs arrive in clusters, and the work the last cluster leaves behind runs after the last arrival.
- By goodput (pages of jobs finished on time) the picture is less favourable: P leads at 12 and 8 GiB (0.089 and 0.088 pages/s against 0.062–0.063), is about level at 6 GiB (0.066 against 0.062), and is behind at 4 GiB (0.043 against 0.067 and 0.072), where it finishes 2 of the 9 long jobs on time against 3: it gains short jobs, which hold few pages, and loses a long one.
- This is one trace (one seed); what changes on others is in the next section. E2 and E3 replay one trace each, so their repeats measure the system's noise, not how much the results depend on the trace.
- The gain rests on few jobs. At 12 GiB P is on time and B1 late for six jobs, the reverse for one (sign test, two-sided p = 0.125); at 8 and 6 GiB five against one (p = 0.22), at 2.5 GiB five against none (p = 0.06). Suggestive, not significant against B1 at any budget, on one trace. (Against B0, which fails every job there, p = 0.03 at 3 GiB and 0.016 at 2.5 GiB.)
- One long job pays for it: a 40-page job takes 263–288 s with P at 4–12 GiB against 126–140 s with B1, and misses its deadline with P only; at 12 GiB the other 8 long jobs finish sooner with P than with B1.
- Some deadlines cannot be met: a one-page job with heavy formulas takes 24–29 s with P at 4–12 GiB against its 15 s deadline.
- The ranking does not hinge on the 5 s per page. Recounting the same runs at 12 GiB with another allowance per page (latencies as measured; EDF would order somewhat differently under another rule), jobs on time for P against B1: 9 against 4 at 2.5 s, 12 against 7 at 5 s, 17 against 13 at 10 s, 19 against 14 at 20 s.
- The output is not identical. At 12 GiB, B1's Markdown equals B0's on 331 of 338 pages, P's on 146; two repeats of P at 4 GiB (E2) agree on 193–199 of 235, at 3 GiB on 136–171. Over 192 differing pages the mean similarity over words (`difflib` ratio, `autojunk` off) is 0.93 (median 0.95), below 0.8 on 7. The likely cause is batch composition (padding changes a recognizer's input), which is not shown here. Neither is better: see the next point.
- Quality does not depend on the system. Scored with OmniDocBench's own evaluation (D-28) on the 308 distinct images of the trace, the saved pages of B0, B1 and P at 12 GiB and of P at 4 GiB agree to the third decimal: normalized edit distance (lower is better) 0.0943–0.0944 for text, 0.1940–0.1941 for formulas and 0.1811–0.1812 for reading order; TEDS 79.90–79.92 for tables. So P's gains are not paid for in quality. These figures compare the systems with one another; they are not a benchmark result, as the trace holds a sample of the dataset's pages.
- H1 on this trace is rejected as stated at 4 and 3 GiB. Its zero-failures part holds at every budget: P fails no job, the baselines fail 3 to 20 from 4 GiB down. Its on-time part is less certain:
  - At 6–12 GiB P leads the better baseline by 4–5 jobs of 20 (11–12 against 7), at 2.5 GiB by 5 (7 against 2), at 4 and 3 GiB by 2 and 1. This is one trace, one run per cell, and not significant over jobs against B1 (above).
  - How large the noise is, is only partly known. Three repeats of P (E2) differ by up to 3 jobs, so the leads of 4–5 are outside its own spread and those of 1–2 are not. But P without OOM recovery spreads by 5 at 4 GiB (9, 14 and 9 jobs), nothing was repeated at 2.5 GiB, and of the baselines only two cells ran twice (above), one of them apart by 2 jobs.
  - So: P is ahead at every budget, by more than its own spread at 6–12 and 2.5 GiB; that the lead is more than noise is likely, not shown by this trace alone. Two more traces were run to test it.

### E1 on two more traces: does the gain depend on the documents?

P and B1 again at 8 and 4 GiB, one run per cell, on two traces drawn with other seeds at the same settings; what would count as what was written down before the runs (D-27). All eight are at commit `369ab73`, clean. Jobs on time of 20, failed jobs in brackets; goodput in pages of jobs on time per second:

| Budget | Trace (short + long jobs, pages) | On time: B1 | P | Short jobs on time: B1 | P | Long: B1 | P | Goodput: B1 | P |
|---|---|---|---|---|---|---|---|---|---|
| 8 GiB | E1's (11 + 9, 338) | 7 | 11 | 4 | 7 | 3 | 4 | 0.063 | 0.088 |
| 8 GiB | seed 14 (15 + 5, 190) | 13 | 16 | 9 | 12 | 4 | 4 | 0.165 | 0.159 |
| 8 GiB | seed 15 (13 + 7, 266) | 9 | 17 | 3 | 11 | 6 | 6 | 0.181 | 0.192 |
| 4 GiB | E1's | 7 (3) | 9 | 4 | 7 | 3 | 2 | 0.072 | 0.043 |
| 4 GiB | seed 14 | 12 (7) | 16 | 12 | 12 | 0 | 4 | 0.019 | 0.158 |
| 4 GiB | seed 15 | 7 | 16 | 3 | 11 | 4 | 5 | 0.123 | 0.166 |

- **At 8 GiB P is ahead on three traces, by more than noise on two of them:** by 4, 3 and 8 jobs, where 4 is the line set beforehand. The gain does not hang on E1's documents; its size does. The new traces alone have twelve jobs on time with P only and one with B1 only (two-sided sign test, p = 0.003), all three have 17 against 2 (p = 0.001). An indication only, since jobs of one trace share a queue.
- **At 4 GiB the direction is the same on both new traces** (16 against 12 and 16 against 7; 15 jobs on time with P only, two with B1 only, p = 0.002; over all three traces 18 against 3, p = 0.001). H1 stays rejected at 4 GiB as it was stated: these traces were not to change that.
- **P failed no job on either trace, at either budget.** B1 failed 7 of 20 at 4 GiB on one of them, all five long documents among them: 171 of the 190 pages. On the other it failed none, so whether it fails depends on the documents.
- **Where the gain comes from is the same as before, but for one cell:** short documents that arrive while a long one is being read. At 8 GiB on the trace with seed 15, eight documents of one or two pages took 1–14 s with P and 31–207 s with B1, against limits of 15 and 20 s. Long documents come out even at 8 GiB, 4 of 5 and 6 of 7 for both. The exception is seed 14 at 4 GiB: there both have 12 short documents on time, and all six that only P has on time, four of them long, are ones that B1 failed.
- **P pays for it where a long document waits.** On seed 14 at 8 GiB a 38-page document took 255 s instead of 167 s and missed its 200 s, so P has 3 more documents on time and slightly less goodput; its page p95 is also higher there (241 s against 213 s). On the same trace at 4 GiB two one-page documents took 29 and 34 s with P and 2–3 s with B1, which had given up most of the work by then.
- **The share on time depends on the trace more than on having 8 or 4 GiB:** over the three traces 0.55, 0.80 and 0.85 for P at 8 GiB, and 0.45, 0.80 and 0.80 at 4; for B1 0.35, 0.65 and 0.45, and 0.35, 0.60 and 0.35. At the same offered load, E1's trace has more long documents and the lowest shares (B1 at 4 GiB has as few on seed 15). So a share on time is a statement about a workload; what carries over is which system has more documents on time. By goodput P is ahead in four of the six cells.
- **One run was set aside.** B1 at 8 GiB on seed 15 failed the arrival check at first (the server registered documents 56 ms late at p95, where 50 are allowed; the cause is not known: tests of other code ran on one core meanwhile, but other programs used no more CPU than in a run that passed) and was run again under rule 6 of D-27. It had 8 documents on time, the run reported 9; so taking the second does not favour P.

### E2: ablation at 4 and 3 GiB

Mean (min–max) over three repeats; another trace than E1 (seed 12: 14 short and 6 long jobs, 235 pages). `results/e2.txt` holds both budgets (the 3 GiB runs were made by a second call, `scripts/e2.sh capacity 3`, when the script took one budget and wrote the summary of that budget only, so the file was made again with `schedocr-bench report` over all 30 runs; the script now takes several budgets in one call).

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

- EDF carries most of the gain at both budgets: without it, short jobs wait behind long ones (0.14 and 0.12 of them on time). At 3 GiB, FIFO also switches models more often (141 loads against 50). Part of this may come from the preference for a resident model, which is switched off together with EDF (§4.6). That preference can also cost P: it puts no bound on the work that goes before an urgent job (03-design §3.15).
- Memory-aware batching: without it on-time rate falls by 0.17 at both budgets, with ranges that do not overlap, and OOMs rise to 211 and 463 against 7 and 38. This cell is fixed batches together with the recovery policy, whose cap grows again after each success: formula batches climb (3, 4, 5, 6, for example) and run out again, over and over. B1 has fixed batches with basic OOM handling and had 5 OOMs at 4 GiB (on E1's trace). So the OOMs, and an unknown part of the loss, come from the two together; the effect of fixed batches alone was not measured.
- OOM recovery: without it, a batch OOM halves the model's cap for the rest of the run. At 4 GiB no job fails, but the caps stay low. The harm is in formula batches, which fell to one input in two repeats (774–784 s of compute against 511–518 s; 0.45 on time) but not in the third (0.70 on time, and the best goodput of any 4 GiB run, 0.117). Text recognition ran batches of 11 inputs on average against 27 and was faster for it (144–145 s against 171–177 s for the same lines), so the largest batch is not the best one for that model. At 3 GiB, 17 single-input text detection OOMs fail 17 of 20 jobs in every repeat; its short p95 is low only because latency percentiles count finished jobs only (the same holds for the baselines' rows with failed jobs in E1).
- Lookahead shows no gain, also at 3 GiB where P evicts 35–62 times a run: the cell with LRU instead is at 0.50 (0.40–0.60) against 0.43 (0.35–0.50), ranges that overlap, with similar evictions (28–52), OOMs and loads. Mean goodput is higher with LRU at both budgets: 0.108 (0.094–0.115) against 0.094 (0.093–0.094) at 4 GiB, 0.047 (0.029–0.058) against 0.031 (0.028–0.034) at 3 GiB, ranges that touch or overlap. On this trace, choosing the victim by next use does no better than by last use, and may do worse. A negative result for this mechanism.

### E3: workers on one GPU (H2)

Mixed trace at 1.5× the E0 capacity (0.4125 pages/s offered; E0 is a 4 GiB worker on another trace: the 8 GiB worker's batches here take 359–368 s for the 146 pages, about 0.40 pages/s if it never waited, so for it the load is only slightly above capacity; seed 13: 17 short and 3 long jobs, 146 pages); mean (min–max) over three repeats, no failed job in any run, every long job on time.

| Layout | On time | Short jobs on time | Goodput pages/s | Throughput pages/s | Slowest short job s | OOMs | Loads |
|---|---|---|---|---|---|---|---|
| 1×8 GiB | 0.80 (0.75–0.90) | 0.77 | 0.315 (0.308–0.322) | 0.330 (0.326–0.332) | 39 | 0 | 5 |
| 2×4 GiB shared | 0.88 (0.85–0.90) | 0.86 | 0.341 (0.339–0.344) | 0.349 (0.347–0.351) | 45 | 4–8 | 10–15 |
| 2×4 GiB fixed | 0.80 (0.75–0.85) | 0.77 | 0.321 (0.318–0.325) | 0.339 (0.339–0.339) | 53 | 2 | 5 |
| 3×4 GiB fixed | 0.80 (0.75–0.85) | 0.77 | 0.323 (0.321–0.325) | 0.339 (0.339–0.339) | 44 | 2–4 | 8 |

- Two 4 GiB workers sharing every kind finish more pages than one 8 GiB worker: throughput +6 % and goodput +8 %, with ranges that do not overlap. Their on-time rate (17.7 against 16 jobs on average) has ranges that overlap.
- H2 is rejected as stated: one worker is as good within noise on the on-time rate. Its throughput part holds.
- Sharing costs reloads: each 4 GiB worker loads every model, and OOM recovery evicts to make room (1, 5 and 0 evictions in the three runs), but the extra loads cost less than the parallel batches gain.
- Fixed placement does not help over sharing: both fixed layouts finish at the same rate in every run (0.339 pages/s to three decimals), the worker holding formula and table being the bottleneck, so a third worker for the other kinds (12 GiB in all, not 8) adds neither throughput nor jobs on time, though a page's median latency falls (17.9–19.1 s against 26.0–26.7 s); D-19 found the same bottleneck with automatic placement.

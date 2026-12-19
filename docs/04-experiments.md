# 4. Experiments

## 4.1. Rules

- Same models, precision, GPU, trace, seed and budget across every system in a comparison.
- One run per configuration by default (E2 and E3: three, D-24). A comparison whose gap is close to run-to-run noise is repeated (`REPEATS=n`) and reported as mean and min–max, as `schedocr-bench report` prints them (a repeat where a field has no value, such as no short job done, is left out of it, and the report says "of k").
- Every run goes through the product as a user would: the bench starts a fresh `schedocr serve` with the run's configuration, waits until it is ready (workers and assembly warmed up), and an open-loop client sends each trace job at its time over HTTP, whatever the server is doing. A job's arrival is stamped by the server when its request comes in, so upload time counts against its deadline.
- `make check-budget` passes for every budget before an experiment uses it; each run checks after the fact that its workers stayed within their budgets (+64 MiB each; on WSL2 the device reading is device-wide, so the check is on the sum) and the whole GPU stayed below capacity − 512 MiB, from a GPU whose processes used at most 1 GiB when the run started (as `env-check` reads it, the driver's reservation apart; more would loosen the check: a run waits up to 30 s for two such readings in a row, else it breaks off as `CRASHED` before its server starts, and is run again; two runs in a row on a busy GPU stop the script) (`schedocr_bench/memory_check.py`, `memory.json`, which also records the processes' use at the start, `busy_at_start_bytes`, and the wait, `waited_free_s`).
- A run is reported only if it ended, passed its memory check, and its client offered the trace's load (every job accepted, and the server stamped jobs when the trace says: arrival lag p95 ≤ 50 ms and no job over 500 ms, since with ~20 jobs a p99 is the slowest job and one hiccup would discard the run (E0's traces of 5 and 10 jobs keep the slowest job as their p95); the arrival lag is from the server's `job_arrived` events against the client's start on the same host clock, `client.json`). The memory check also fails if the device sampler stopped or took fewer than a quarter of its samples (`memory.json`, `sampled`), and a run whose event log is cut short is not reported. `verdict.json` records this for every run that started, including one that broke off (`CRASHED`: the scripts run it again at once, up to `RUN_TRIES=3` tries, each kept under `.crashed/`); `schedocr-bench report` leaves the others out and names them with the reason. A stored trace must be byte for byte what the generator makes now, or the script stops.
- Every result directory holds: the event log, the resolved config with the git commit (dirty if `src/`, `configs/`, `scripts/` or `pyproject.toml` differ from it or hold new files) and the command line, a copy of the profile used (`profile.yaml`), the client's log, the server's log, and `nvidia-smi` before and after (bounded at 30 s; a hang is noted in the file). Runs can be logged to MLflow afterwards (`make mlflow-log`).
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
| Latency | Page p50/p95/p99; short-job (≤ 2 pages) p95; long-job seconds per page |
| Memory | Device peak sampled every 20 ms through the run vs. workers × budget, allocator high-water mark per worker (`memory.json`); OOM count (batches and model loads, apart); failed jobs |
| Model churn | Loads and evictions per run (`report` shows loads; every metric is in `metrics.json`) |

## 4.6. Experiment list

| ID | Question | Systems | Variable |
|---|---|---|---|
| E0 | Precondition | P | Budget check, smoke run, capacity; every load below is chosen from it |
| E1 | RQ1 | B0, B1, P | Budget 12, 8, 6, 4, 3, 2.5 GiB (12 GiB is about the most a 16 GiB card leaves one worker), mixed trace at 0.8× capacity |
| E2 | RQ1 | P | Ablation at 4 GiB: remove EDF (with its preference for a resident model, §3.4 of 03-design) / memory-aware batching / lookahead / OOM recovery one at a time; mixed trace at 0.8× capacity; three repeats |
| E3 | RQ2 | P×1; P×n shared, fixed | Mixed trace at 1.5× one worker's capacity, so one worker cannot keep up: 8 GiB as 1×8 and 2×4 (shared, fixed); then 3×4 fixed; three repeats |

What these can and cannot show (checked on earlier runs):

- The five models' weights are 1.1 GiB in all, so every E1 budget holds them all: B1's LRU never evicts (no B1 run did), and B0 and B1 differ only in when models load. Memory pressure here comes from activations, and only P evicts to make room for them, so B0 against B1 does not measure residency policies, and differences between them come from batching and OOM behaviour.
- Lookahead against LRU matters only where P evicts: in E1, P evicted 95, 41 and 8 times at 2.5, 3 and 4 GiB; in E2 at 4 GiB (another trace) the full planner evicted 0, 0 and 1 times over three repeats and the cell without lookahead never, so that cell measures little.
- Whether one input runs out of memory depends on what ran before (the allocator's cached and fragmented blocks, shaped by the policy), not only on the free memory: in E2 the same 11 text detection inputs failed alone at the same room in all three repeats without recovery, while with it they mostly ran without an OOM (0, 0 and 1 such OOMs). Basic OOM handling (B0, B1, E2 without recovery) fails the job on such an OOM, so part of their failures comes from that history, not from the input alone.
- A model that runs one input at a time (text detection) learns no activation scale from its OOMs, only per-input floors: the next large page is underestimated again (a known limit; P had 43 such OOMs at 2.5 GiB in E1).

## 4.7. Running them

One script per experiment, `scripts/e0.sh` … `scripts/e3.sh`, all built on `scripts/lib.sh`:

- run E0 first; it prints the capacity that the others take as an argument;
- traces are made by the script from a fixed seed, so a rerun sees the same input;
- E0 and E1 run every configuration once, E2 and E3 three times; `REPEATS=n` (E1–E3; E0 runs once) runs each n times, repeat by repeat, so drift spreads over all configurations;
- results go to `results/runs/<experiment>/<configuration>_r<k>`, the summary to `results/<experiment>.txt`; a finished run is not run again unless another command (another trace, say) or other code made it (a commit that changes `src/`, `configs/`, `scripts/` or `pyproject.toml`, or uncommitted changes to those; it is moved to `.superseded/`; docs, committed or not, change nothing; the paths that count as code are `provenance.CODE`, which `lib.sh` reads), and a script refuses to start a run while the code has uncommitted changes, and a half-done one is cleared, so a stopped script is simply restarted;
- `RETRY_UNREPORTED=1` runs again every run that ended without being reported; the old run is moved to `results/runs/<experiment>/.unreported/`, so the reason it was left out can still be checked;
- `PORT=8000` has every run's server listen on port 8000, where `make monitoring` (Prometheus, Grafana) looks; Prometheus then scrapes `/metrics` every 5 s, a little CPU in the server being measured, and each run records how often it was scraped (`metrics_scrapes` in `config.json`): compare latencies only between runs alike in this;
- Ctrl-C stops the script, not just its run; a run that breaks off on every one of `RUN_TRIES` tries stops the script too (its cause will not go away by itself), and the script started again tries it again;
- `DRY=1` prints the commands without running anything.

Order: E0 first, then E1 … E3 in any order.

## 4.8. Results

Capacity (E0): 0.303 pages/s for P at 4 GiB on the mixed mix, from one burst of 10 jobs (133 pages), at `674f566` (the smoke run is older, at `6f73477`). E1 and E2 ran at commit `674f566`, E3 at `4a96daa`. Of the changes between them, the OOM cap fix changes nothing in E1 and E2 (one worker never has two batches in flight). Clipping region and text-line boxes to the page, dropping text lines whose crop is under 1 px, and pairing table results with the right table regions matter only for boxes that lie outside their page; under the old code such a box crashed the worker, and no E1 or E2 run had a crash, so they change nothing there either, except that a region or text line partly outside its page now gets a clipped size, which may change batching and cannot be checked from the data. Bounded read-ahead of page images, and decoding a page a worker waits for in threads of its own, change when images are ready, the same for every system, so comparisons within an experiment hold but absolute latencies of E1/E2 and E3 are not compared. E1–E3 runs have 20 jobs; raw summaries in `results/e<k>.txt`.

### E1: budget sweep (H1)

On-time rate, one run per cell; failed jobs in brackets.

| Budget | B0 | B1 | P |
|---|---|---|---|
| 12 GiB | 0.35 | 0.35 | 0.55 |
| 8 GiB | 0.35 | 0.35 | 0.55 |
| 6 GiB | 0.35 | 0.35 | 0.55 |
| 4 GiB | 0.35 (3) | 0.35 | 0.55 |
| 3 GiB | 0.00 (20) | 0.15 (17) | 0.30 |
| 2.5 GiB | 0.00 (20) | 0.10 (18) | 0.30 (1) |

- From 4 GiB up, P finishes 11 jobs on time against 7 for either baseline. The gain is in short jobs (0.73 against 0.36 on time; short-job p95 54–77 s against 342–408 s); long jobs are on time at the same rate (0.33). E2 puts run-to-run noise at about one job, so the gap is well outside it.
- At 3 and 2.5 GiB the baselines fail most jobs; P fails one at 2.5 GiB and keeps going through OOM recovery and reloads (35–47 OOMs, 46–96 loads per run).
- The first P run at 3 GiB was not reported (arrival lag p99 67 ms, above the 50 ms limit). It was run again after E2 with `RETRY_UNREPORTED=1`, on the same commit and trace; the rerun is the one reported. The first run's directory was not kept, so its other figures are lost (runs left out this way are now kept, §4.7).
- P keeps up on average but not with the bursts. From 4 GiB up, while it has work P finishes 0.31–0.34 pages/s, at or above the 0.303 capacity, and its queue empties six times before the end of a run. Long jobs come in clusters, though (40 and 36 pages within 17 s early on; four of 30–43 pages within 50 s; 41 and 39 pages near the end), so jobs behind them wait and the last job ends 286–364 s after the last arrival; only 3 of 9 long jobs are on time even at 12 GiB. Throughput (0.196–0.205 pages/s, first arrival to last finish) is below the offered 0.242 because of that tail: work the last burst left behind.
- H1 holds: P has the higher on-time rate at every budget and fails no job down to 3 GiB; the one job it fails at 2.5 GiB is failed by both baselines too.

### E2: ablation at 4 GiB

Mean (min–max) over three repeats.

| Variant | On time | Short jobs on time | Short p95 s | Failed | OOMs |
|---|---|---|---|---|---|
| P | 0.72 (0.70–0.75) | 0.81 | 193 | 0 | 5–6 |
| without EDF | 0.27 (0.25–0.30) | 0.16 | 376 | 0 | 4–10 |
| without memory-aware batching | 0.67 (0.65–0.70) | 0.74 | 239 | 0 | 12–18 |
| without lookahead | 0.72 (0.70–0.75) | 0.81 | 195 | 0 | 5 |
| without OOM recovery | 0.37 (0.35–0.40) | 0.45 | 25 | 11 | 13 |

- EDF carries most of the gain: without it, short jobs wait behind long ones.
- Memory-aware batching cuts OOMs to about a third (5–6 against 12–18) and short-job p95 from 213–259 s to 189–197 s; its on-time difference (14–15 against 13–14 jobs) is within noise.
- Lookahead shows no effect: on this trace P at 4 GiB evicts a model in one run of three (one eviction, after an OOM), so residency has almost no choice to make. Lookahead can only show an effect where models are evicted often, as on the E1 trace at 4 GiB (8 evictions) and below; this ablation does not test that.
- Without OOM recovery, a batch OOM only halves the cap and an OOM on a single input fails its job: 11 of 20 jobs fail every time. Its short p95 is low only because latency percentiles count finished jobs only (the same holds for the baselines' rows with failed jobs in E1).

### E3: workers on one GPU (H2)

Mixed trace at 1.5× one worker's capacity (0.4545 pages/s offered); mean (min–max) over three repeats, no failed job in any run. Every run is at `4a96daa`; the `config.json` of all but the first says dirty because docs and scripts were edited in the checkout while E3 ran (code fixes were made in a separate worktree, so `src/` and `configs/` were not touched; nothing in the runs records this), and the script had read `scripts/lib.sh` before it changed.

| Layout | On time | Short jobs on time | Goodput pages/s | Throughput pages/s | Short p95 s | OOMs | Loads |
|---|---|---|---|---|---|---|---|
| 1×8 GiB | 0.80 (0.75–0.90) | 0.77 | 0.324 (0.317–0.334) | 0.339 (0.335–0.343) | 44 | 0 | 5 |
| 2×4 GiB shared | 0.85 (0.80–0.90) | 0.82 | 0.366 (0.362–0.368) | 0.377 (0.376–0.377) | 44 | 4–11 | 10–28 |
| 2×4 GiB fixed | 0.80 (0.75–0.85) | 0.76 | 0.342 (0.335–0.351) | 0.361 (0.357–0.366) | 58 | 2 | 5 |
| 3×4 GiB fixed | 0.70 (0.65–0.75) | 0.65 | 0.339 (0.336–0.341) | 0.364 (0.363–0.366) | 46 | 2–3 | 8 |

- Two 4 GiB workers sharing every kind finish more pages than one 8 GiB worker: throughput +11 % and goodput +13 %, with ranges that do not overlap. Their on-time rate (17 against 16 jobs on average) is within noise. One 8 GiB worker runs at 0.37–0.39 pages/s while it has work, below the 0.4545 offered; two 4 GiB workers sharing every kind run at 0.42–0.46, about the offered load.
- H2 is rejected as stated: one worker is as good within noise on the on-time rate. Its throughput part holds (+11 %, ranges disjoint).
- Sharing costs reloads: each 4 GiB worker loads every model, and OOM recovery evicts to make room (0, 5 and 18 evictions in the three runs), but the extra loads cost less than the parallel batches gain.
- Fixed placement does not help over sharing: with formula and table on a worker of their own, that worker is the bottleneck, and a third worker for the other kinds (12 GiB in all, not 8) does not help either: its on-time rate is 0.70 (0.65–0.75), two to three jobs below the other layouts; D-19 found the same bottleneck with automatic placement.

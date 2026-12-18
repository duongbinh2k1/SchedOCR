# Shared by the experiment scripts (docs/04-experiments.md). Source it; do not run it.
#
# Every script has the same shape:
#   - its traces are made here, from a fixed seed, so a first run and a rerun see the same input;
#   - each configuration runs once; REPEATS=n runs it n times, repeat by repeat, so slow drift
#     of the machine spreads over all configurations instead of falling on the last ones;
#   - each run starts its own server (`schedocr serve`) and replays the trace against it over
#     HTTP; results go to results/runs/<experiment>/<configuration>_r<k>;
#   - a run that has a verdict.json ended (reported or not) and is not run again; a run left
#     half done is cleared and run again, so an interrupted script can simply be restarted;
#   - at the end, `schedocr-bench report` over the experiment's runs goes to
#     results/<experiment>.txt (runs that are not reported are named there, with the reason).
# DRY=1 prints the commands instead of running them.

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

export LD_LIBRARY_PATH=/usr/lib/wsl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
BENCH=(.venv/bin/python -m schedocr_bench.cli)
REPEATS=${REPEATS:-1}
DRY=${DRY:-}
TRACES=results/traces
RUNS=results/runs

# Mixed traces: 70 % short jobs (1-2 pages), the rest 20-46 pages (about 11 pages a job).
JOBS=${JOBS:-20}
declare -A traces=()

say() { echo "[$(date +%H:%M:%S)] $*"; }

do_or_print() {
  if [ -n "$DRY" ]; then
    echo "  $*" >&2
  else
    "$@"
  fi
}

# make_trace name mix pages-per-s seed [jobs]: a Poisson trace, made once.
make_trace() {
  local path=$TRACES/$1.jsonl
  mkdir -p "$TRACES"
  [ -f "$path" ] || do_or_print "${BENCH[@]}" trace "$path" --mix "$2" \
    --pages-per-s "$3" --seed "$4" --jobs "${5:-$JOBS}" >/dev/null
  echo "$path"
}

# run experiment config repeat command...: one run into results/runs/<experiment>/<config>_r<k>.
# The command gets --out appended. A failure is reported and the script goes on.
run() {
  local out=$RUNS/$1/$2_r$3
  shift 3
  if [ -f "$out/verdict.json" ]; then
    say "$out: done already"
    return
  fi
  if [ -n "$DRY" ]; then
    echo "  $* --out $out"
    return
  fi
  rm -rf "$out"
  mkdir -p "$(dirname "$out")"
  say "$out: running"
  if "$@" --out "$out" >"$out.log" 2>&1; then
    "${BENCH[@]}" report "$out" >/dev/null || true
    say "$out: $(tail -1 "$out.log")"
  else
    say "$out: FAILED (see $out.log)"
  fi
}

# report experiment: the metrics of every run of the experiment, to results/<experiment>.txt.
report() {
  [ -n "$DRY" ] && return
  local dirs=()
  for d in "$RUNS/$1"/*/; do
    [ -f "$d/events.jsonl" ] && dirs+=("${d%/}")
  done
  [ ${#dirs[@]} -gt 0 ] || return 0
  "${BENCH[@]}" report "${dirs[@]}" | tee "results/$1.txt"
}

# times load factor: load x factor.
times() { python3 -c "print(round($1 * $2, 4))"; }

# tag 0.15 -> 015, for names.
tag() { echo "${1/./}"; }

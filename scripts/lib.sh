# Shared by the experiment scripts (docs/04-experiments.md §4.7). Source it; do not run it.
#
# A script says what to run: its traces, budgets and configurations. How a run is made, kept
# or made again is in `schedocr-bench attempt`. From the environment:
#   DRY=1       print what would be done, and do nothing (unset: do it)
#   REPEATS=n   repeats of each configuration (where a script has them)
#   RERUN=...   make finished runs again: unreported, stale (made by other code), or both
#   PORT=8000   the servers listen where `make monitoring` (Prometheus, Grafana) looks
# A script that stopped, or was stopped with Ctrl-C, is simply started again.

set -euo pipefail
shopt -s inherit_errexit  # a failure inside $(...) stops the script too
trap 'echo "interrupted" >&2; exit 130' INT  # Ctrl-C stops the script, not just its run
cd "$(dirname "${BASH_SOURCE[0]}")/.."

# this checkout's code, whatever checkout the environment was installed from (a git worktree
# may share the environment of another)
export PYTHONPATH=$PWD/src${PYTHONPATH:+:$PYTHONPATH}
export LD_LIBRARY_PATH=/usr/lib/wsl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
BENCH=(.venv/bin/python -m schedocr_bench.cli)
REPEATS=${REPEATS:-1}
case ${DRY:-} in "" | 0 | no | false) DRY= ;; *) DRY=1 ;; esac
export DRY  # one meaning here and in `attempt`
RAN=()  # the runs this script asked for: what report() reports

say() { echo "[$(date +%H:%M:%S)] $*"; }

do_or_print() { if [ -n "$DRY" ]; then echo "  $*" >&2; else "$@"; fi; }

# check_budgets gib...: the runtime keeps to each budget, before a run relies on it.
check_budgets() {
  local budget
  for budget in "$@"; do
    say "budget check at ${budget} GiB"
    do_or_print make check-budget BUDGET_GIB="$budget"
  done
}

# make_trace name trace-options...: a trace of the mixed mix, seeded; prints its path. One
# that is stored already must be what the generator makes now, or the script stops.
make_trace() {
  local path=results/traces/$1.jsonl
  do_or_print "${BENCH[@]}" trace "$path" --mix mixed "${@:2}" >&2
  echo "$path"
}

# run experiment config repeat trace replay-options...: one run, unless it is there already.
run() {
  local out=results/runs/$1/$2_r$3
  RAN+=("$out")
  "${BENCH[@]}" attempt "$out" -- "${@:4}"  # it reads DRY, RERUN and PORT itself
}

# report experiment: the metrics of the runs this script asked for (not those of
# configurations it no longer runs), to results/<experiment>.txt.
report() {
  [ -n "$DRY" ] || "${BENCH[@]}" report "${RAN[@]}" | tee "results/$1.txt"
}

# scale_load load factor: load x factor.
scale_load() { python3 -c "print(round($1 * $2, 4))"; }

# tag 0.15 -> 015, for names.
tag() { echo "${1/./}"; }

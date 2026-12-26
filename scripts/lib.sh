# Shared by the experiment scripts (docs/04-experiments.md §4.7); source it. Environment:
#   DRY=1       print what would be done, and do nothing (unset: do it)
#   REPEATS=n   repeats of each configuration (where a script has them)
#   RERUN=...   make finished runs again: unreported, stale (made by other code), or both
#   PORT=8000   the servers listen where `make monitoring` (Prometheus, Grafana) looks
# To go on after a script stopped, start it again.

set -euo pipefail
shopt -s inherit_errexit  # a failure inside $(...) stops the script too
trap 'echo "interrupted" >&2; exit 130' INT  # Ctrl-C stops the script, not just its run
cd "$(dirname "${BASH_SOURCE[0]}")/.."

# this checkout's code, even in a git worktree that shares another's environment
export PYTHONPATH=$PWD/src${PYTHONPATH:+:$PYTHONPATH}
export LD_LIBRARY_PATH=/usr/lib/wsl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
BENCH=(.venv/bin/python -m schedocr_bench.cli)
REPEATS=${REPEATS:-1}
case ${DRY:-} in "" | 0 | no | false) DRY= ;; *) DRY=1 ;; esac
export DRY  # one meaning here and in `attempt`
RAN=()  # the runs that report() reports

say() { echo "[$(date +%H:%M:%S)] $*"; }

do_or_print() { if [ -n "$DRY" ]; then echo "  $*" >&2; else "$@"; fi; }

# check_budgets gib...: check that the runtime keeps to each budget.
check_budgets() {
  local budget
  for budget in "$@"; do
    say "budget check at ${budget} GiB"
    do_or_print make check-budget BUDGET_GIB="$budget"
  done
}

# make_trace name trace-options...: a mixed trace; prints its path. Stops if the stored one differs.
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

# report experiment: the metrics of this script's runs, to results/<experiment>.txt.
report() {
  [ -n "$DRY" ] || "${BENCH[@]}" report "${RAN[@]}" | tee "results/$1.txt"
}

scale_load() { python3 -c "print(round($1 * $2, 4))"; }

# tag 0.15 -> 015, for names.
tag() { echo "${1/./}"; }

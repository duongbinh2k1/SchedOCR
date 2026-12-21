#!/usr/bin/env bash
# E2 (RQ1): P with one mechanism reverted at a time, one worker, mixed trace.
# Usage: scripts/e2.sh capacity [budget-gib ...]   (default 4; capacity from e0)
# Budgets in one call, so results/e2.txt reports them all: scripts/e2.sh capacity 4 3
# Three repeats by default (D-16): the gaps are a few jobs.
REPEATS=${REPEATS:-3}
source "$(dirname "$0")/lib.sh"
load=$(scale_load "${1:?usage: scripts/e2.sh capacity [budget-gib ...]}" 0.8)
budgets=("${@:2}")
[ ${#budgets[@]} -gt 0 ] || budgets=(4)
for budget in "${budgets[@]}"; do
  say "budget check at ${budget} GiB"
  do_or_print make check-budget BUDGET_GIB="$budget"
done
trace=$(make_trace "e2_mixed_l$(tag "$load")" mixed "$load" 12)
cells=("full -" "no_edf order=fifo" "no_memory batch=fixed" "no_lookahead residency=lru"
  "no_recover oom=basic")
for r in $(seq 1 "$REPEATS"); do
  for budget in "${budgets[@]}"; do
    for cell in "${cells[@]}"; do
      set -- $cell
      extra=()
      [ "$2" = - ] || extra=(--set "$2")
      run e2 "$1_${budget}g" "$r" "${BENCH[@]}" replay "$trace" --policy P \
        --budget-gib "$budget" "${extra[@]}"
    done
  done
done
report e2

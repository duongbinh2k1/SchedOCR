#!/usr/bin/env bash
# E2 (Q1): P with one mechanism reverted at a time, one worker, mixed trace.
# Usage: scripts/e2.sh capacity [budget-gib ...]   (default 4; capacity from e0)
# Budgets in one call, so results/e2.txt reports them all: scripts/e2.sh capacity 4 3
# Three repeats by default (D-16): the gaps are a few jobs.
REPEATS=${REPEATS:-3}
source "$(dirname "$0")/lib.sh"
load=$(scale_load "${1:?usage: scripts/e2.sh capacity [budget-gib ...]}" 0.8)
budgets=("${@:2}")
[ ${#budgets[@]} -gt 0 ] || budgets=(4)
check_budgets "${budgets[@]}"
trace=$(make_trace "e2_mixed_l$(tag "$load")" --pages-per-s "$load" --seed 12 --jobs 20)
# a name, then the switches it sets
cells=("full" "no_edf --set order=fifo" "no_memory --set batch=fixed"
  "no_lookahead --set residency=lru" "no_recover --set oom=basic")
for r in $(seq 1 "$REPEATS"); do
  for budget in "${budgets[@]}"; do
    for cell in "${cells[@]}"; do
      set -- $cell
      run e2 "$1_${budget}g" "$r" "$trace" --policy P --budget-gib "$budget" "${@:2}"
    done
  done
done
report e2

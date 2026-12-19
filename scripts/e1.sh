#!/usr/bin/env bash
# E1 (RQ1, H1): B0, B1 and P on one worker as the budget shrinks, mixed trace.
# Usage: scripts/e1.sh capacity   (capacity: pages/s of P on the mixed mix at 4 GiB, from e0)
# Load: 0.8 x capacity, so P keeps up at 4 GiB on average; bursts of long jobs still make
# some of them late (docs/04-experiments.md §4.8). The same for every system and budget.
# Budgets: 12 GiB is about the most a 16 GiB card leaves one worker (desktop + headroom).
source "$(dirname "$0")/lib.sh"
load=$(scale_load "${1:?usage: scripts/e1.sh capacity}" 0.8)
trace=$(make_trace "e1_mixed_l$(tag "$load")" mixed "$load" 11)
budgets=(12 8 6 4 3 2.5)
for budget in "${budgets[@]}"; do
  say "budget check at ${budget} GiB"
  do_or_print make check-budget BUDGET_GIB="$budget"
done
for r in $(seq 1 "$REPEATS"); do
  for budget in "${budgets[@]}"; do
    for system in B0 B1 P; do
      run e1 "${system}_${budget}g" "$r" "${BENCH[@]}" replay "$trace" \
        --policy "$system" --budget-gib "$budget"
    done
  done
done
report e1

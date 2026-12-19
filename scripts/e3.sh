#!/usr/bin/env bash
# E3 (RQ2, H2): one worker vs several on one GPU, shared or split kinds, mixed trace.
# Usage: scripts/e3.sh capacity   (P on the mixed mix at 4 GiB, from e0)
# Load: 1.5 x one worker's capacity, so one worker cannot keep up. 8 GiB as 1x8 and 2x4
# (shared, fixed); then 3x4 fixed, a third worker for the kinds other than formula and table.
REPEATS=${REPEATS:-3}
source "$(dirname "$0")/lib.sh"
load=$(scale_load "${1:?usage: scripts/e3.sh capacity}" 1.5)
for budget in 8 4; do
  say "budget check at ${budget} GiB"
  do_or_print make check-budget BUDGET_GIB="$budget"
done
trace=$(make_trace "e3_mixed_l$(tag "$load")" mixed "$load" 13)
cells=("1 8 shared" "2 4 shared" "2 4 fixed" "3 4 fixed")
for r in $(seq 1 "$REPEATS"); do
  for cell in "${cells[@]}"; do
    set -- $cell
    run e3 "$1x$2_$3" "$r" "${BENCH[@]}" replay "$trace" --policy P \
      --workers "$1" --budget-gib "$2" --set placement="$3"
  done
done
report e3

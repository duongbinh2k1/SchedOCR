#!/usr/bin/env bash
# E5 (RQ4, H4): B1, P and P+admission as the offered load grows past capacity, one worker.
# Usage: scripts/e5.sh capacity [budget-gib]   (P on the mixed mix, from e0; default 4 GiB)
# Loads: 0.25, 0.5, 1, 1.5 and 2 x capacity (04-experiments §4.4).
source "$(dirname "$0")/lib.sh"
budget=${2:-4}
for factor in 0.25 0.5 1 1.5 2; do
  load=$(times "$1" "$factor")
  traces[$factor]=$(make_trace "e5_mixed_l$(tag "$load")" mixed "$load" 15)
done
for r in $(seq 1 "$REPEATS"); do
  for factor in 0.25 0.5 1 1.5 2; do
    for system in B1 P P+admission; do
      run e5 "x$(tag "$factor")_$(echo "$system" | tr 'A-Z+' 'a-z_')_${budget}g" "$r" \
        "${SCHEDOCR[@]}" replay "${traces[$factor]}" --baseline "$system" --budget-gib "$budget"
    done
  done
done
report e5

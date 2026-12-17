#!/usr/bin/env bash
# E4 (RQ3, H3): B1, P and P+admission as the offered load grows past capacity, one worker.
# Usage: scripts/e4.sh capacity [budget-gib]   (P on the mixed mix, from e0; default 4 GiB)
# Loads: 0.5, 1 and 2 x capacity (04-experiments §4.4).
source "$(dirname "$0")/lib.sh"
budget=${2:-4}
for factor in 0.5 1 2; do
  load=$(times "$1" "$factor")
  traces[$factor]=$(make_trace "e4_mixed_l$(tag "$load")" mixed "$load" 15)
done
for r in $(seq 1 "$REPEATS"); do
  for factor in 0.5 1 2; do
    for system in B1 P P+admission; do
      run e4 "x$(tag "$factor")_$(echo "$system" | tr 'A-Z+' 'a-z_')_${budget}g" "$r" \
        "${SCHEDOCR[@]}" replay "${traces[$factor]}" --baseline "$system" --budget-gib "$budget"
    done
  done
done
report e4

#!/usr/bin/env bash
# E1 (RQ1, H1): B0, B1 and P on one worker as the budget shrinks, mixed trace.
# Usage: scripts/e1.sh capacity   (capacity: pages/s of P on the mixed mix at 4 GiB, from e0)
# Load: asked for at 0.8 x capacity; the trace was made before traces were scaled to the exact
# load (D-17) and offers 1.0 x capacity.
# Budgets: 12 GiB is about the most a 16 GiB card leaves one worker (desktop + headroom).
source "$(dirname "$0")/lib.sh"
load=$(times "$1" 0.8)
trace=$(make_trace "e1_mixed_l$(tag "$load")" mixed "$load" 11)
for r in $(seq 1 "$REPEATS"); do
  for budget in 12 8 6 4 3 2.5; do
    for system in B0 B1 P; do
      run e1 "${system}_${budget}g" "$r" "${SCHEDOCR[@]}" replay "$trace" \
        --baseline "$system" --budget-gib "$budget"
    done
  done
done
report e1

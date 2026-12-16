#!/usr/bin/env bash
# E6 (H5): P vs the industrial baseline (PaddleX serving behaviour, D-12) at equal budget,
# mixed traces at 0.5, 1 and 1.5 x capacity.
# Usage: scripts/e6.sh capacity [budget-gib]   (P on the mixed mix at that budget; default 8)
source "$(dirname "$0")/lib.sh"
budget=${2:-8}
for factor in 0.5 1 1.5; do
  load=$(times "$1" "$factor")
  traces[$factor]=$(make_trace "e6_mixed_l$(tag "$load")" mixed "$load" 16)
done
for r in $(seq 1 "$REPEATS"); do
  for factor in 0.5 1 1.5; do
    trace=${traces[$factor]}
    run e6 "x$(tag "$factor")_paddlex_${budget}g" "$r" "${SCHEDOCR[@]}" paddlex-serving \
      "$trace" --budget-gib "$budget"
    run e6 "x$(tag "$factor")_p_${budget}g" "$r" "${SCHEDOCR[@]}" replay "$trace" \
      --baseline P --budget-gib "$budget"
  done
done
report e6

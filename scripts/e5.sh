#!/usr/bin/env bash
# E5 (H4): P vs the industrial baseline (PaddleX serving behaviour, D-12) at equal budget,
# one mixed trace at the capacity measured by e0.
# Usage: scripts/e5.sh capacity [budget-gib]   (P on the mixed mix, from e0; default 8 GiB)
source "$(dirname "$0")/lib.sh"
budget=${2:-8}
trace=$(make_trace "e5_mixed_l$(tag "$1")" mixed "$1" 16)
for r in $(seq 1 "$REPEATS"); do
  run e5 "paddlex_${budget}g" "$r" "${SCHEDOCR[@]}" paddlex-serving "$trace" --budget-gib "$budget"
  run e5 "p_${budget}g" "$r" "${SCHEDOCR[@]}" replay "$trace" --baseline P --budget-gib "$budget"
done
report e5

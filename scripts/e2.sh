#!/usr/bin/env bash
# E2 (RQ1): P with one mechanism reverted at a time, one worker, mixed trace.
# Usage: scripts/e2.sh capacity [budget-gib]   (default 4; capacity from e0)
# Load: asked for at 0.8 x capacity; the trace was made before traces were scaled to the exact
# load (D-17) and offers 1.2 x capacity.
source "$(dirname "$0")/lib.sh"
budget=${2:-4}
load=$(times "$1" 0.8)
trace=$(make_trace "e2_mixed_l$(tag "$load")" mixed "$load" 12)
cells=("full -" "no_edf order=fifo" "no_memory batch=fixed" "no_lookahead residency=lru"
  "no_recover oom=basic")
for r in $(seq 1 "$REPEATS"); do
  for cell in "${cells[@]}"; do
    set -- $cell
    extra=()
    [ "$2" = - ] || extra=(--set "$2")
    run e2 "$1_${budget}g" "$r" "${SCHEDOCR[@]}" replay "$trace" --baseline P \
      --budget-gib "$budget" "${extra[@]}"
  done
done
report e2

#!/usr/bin/env bash
# E3 (RQ2, H2): one worker vs several on one GPU, each placement, mixed trace.
# Usage: scripts/e3.sh capacity   (P on the mixed mix at 4 GiB, from e0)
# Load: 1.5 x one worker's capacity, so one worker cannot keep up and more workers or a
# better placement can show. 8 GiB as 1x8 and 2x4 (shared, fixed, auto); then 12 GiB as
# 3x4, where the fixed split leaves formula and table on one worker and auto may give them
# several.
source "$(dirname "$0")/lib.sh"
load=$(times "$1" 1.5)
trace=$(make_trace "e3_mixed_l$(tag "$load")" mixed "$load" 13 15)
cells=("1 8 shared" "2 4 shared" "2 4 fixed" "2 4 auto" "3 4 fixed" "3 4 auto")
for r in $(seq 1 "$REPEATS"); do
  for cell in "${cells[@]}"; do
    set -- $cell
    run e3 "$1x$2_$3" "$r" "${SCHEDOCR[@]}" replay "$trace" --baseline P \
      --workers "$1" --budget-gib "$2" --set placement="$3"
  done
done
report e3

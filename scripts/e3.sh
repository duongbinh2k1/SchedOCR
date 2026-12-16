#!/usr/bin/env bash
# E3 (RQ2, H2): one worker vs several on one GPU, each placement; mixed and formula traces.
# Usage: scripts/e3.sh capacity-mixed capacity-formula   (P at 4 GiB, from e0)
# Load: 0.8 x one worker's capacity, so one worker nearly keeps up and more workers can help.
# 8 GiB as 1x8 and 2x4; then 12 GiB as 1x12, 2x6, 3x4, 4x3, where the fixed split leaves
# formula on one worker and auto may give it several.
source "$(dirname "$0")/lib.sh"
declare -A capacity=([mixed]=$1 [formula]=$2)
cells=("1 8 shared" "2 4 shared" "2 4 fixed" "2 4 auto" "1 12 shared"
  "2 6 fixed" "2 6 auto" "3 4 fixed" "3 4 auto" "4 3 fixed" "4 3 auto")
for mix in mixed formula; do
  load=$(times "${capacity[$mix]}" 0.8)
  traces[$mix]=$(make_trace "e3_${mix}_l$(tag "$load")" "$mix" "$load" 13 15)
done
for r in $(seq 1 "$REPEATS"); do
  for mix in mixed formula; do
    for cell in "${cells[@]}"; do
      set -- $cell
      run e3 "${mix}_$1x$2_$3" "$r" "${SCHEDOCR[@]}" replay "${traces[$mix]}" --baseline P \
        --workers "$1" --budget-gib "$2" --set placement="$3"
    done
  done
done
report e3

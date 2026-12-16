#!/usr/bin/env bash
# E7 (quality): P against the reference PP-StructureV3 pipeline on every OmniDocBench page,
# scored with `schedocr score` (D-11: Overall within 1 point, no headline metric clearly worse).
# Usage: scripts/e7.sh [budget-gib] [limit]   (default 8 GiB, all 1651 pages)
# Output does not depend on timing, so one run each; B0 is scored too, as the planner-free check.
source "$(dirname "$0")/lib.sh"
budget=${1:-8}
limit=${2:-0}
trace=$TRACES/e7_$([ "$limit" = 0 ] && echo all || echo "limit$limit").jsonl
mkdir -p "$TRACES"
[ -f "$trace" ] || do_or_print "${SCHEDOCR[@]}" trace "$trace" --mix mixed --each-page-once \
  --limit "$limit" --pages-per-s 0.25 --seed 17 >/dev/null
run e7 reference 1 "${SCHEDOCR[@]}" reference "$trace"
for system in B0 P; do
  run e7 "${system}_${budget}g" 1 "${SCHEDOCR[@]}" replay "$trace" --baseline "$system" \
    --budget-gib "$budget"
done
say "scoring"
do_or_print "${SCHEDOCR[@]}" score "$RUNS/e7/reference_r1" "$RUNS/e7/B0_${budget}g_r1" \
  "$RUNS/e7/P_${budget}g_r1" --cdm

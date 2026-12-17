#!/usr/bin/env bash
# E6 (quality): P against the reference PP-StructureV3 pipeline on OmniDocBench pages, scored
# with `schedocr score` (D-11: Overall within 1 point, no headline metric clearly worse).
# Usage: scripts/e6.sh [budget-gib] [limit]   (default 8 GiB, 200 pages; limit 0 = all 1651)
# Output does not depend on timing, so one run each.
source "$(dirname "$0")/lib.sh"
budget=${1:-8}
limit=${2:-200}
trace=$TRACES/e6_$([ "$limit" = 0 ] && echo all || echo "limit$limit").jsonl
mkdir -p "$TRACES"
[ -f "$trace" ] || do_or_print "${SCHEDOCR[@]}" trace "$trace" --mix mixed --each-page-once \
  --limit "$limit" --pages-per-s 0.25 --seed 17 >/dev/null
run e6 reference 1 "${SCHEDOCR[@]}" reference "$trace"
run e6 "P_${budget}g" 1 "${SCHEDOCR[@]}" replay "$trace" --baseline P --budget-gib "$budget"
say "scoring"
do_or_print "${SCHEDOCR[@]}" score "$RUNS/e6/reference_r1" "$RUNS/e6/P_${budget}g_r1" --cdm

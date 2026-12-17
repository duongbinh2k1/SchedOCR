#!/usr/bin/env bash
# E0, before any experiment (04-experiments §4.1): the budget check, a smoke run, then the
# capacity of P per mix, from which every other script's load is chosen.
# Usage: scripts/e0.sh [budget-gib]   (default 4)
# Capacity = pages/s of P with every job queued at once (a burst trace); one run per mix
# (mixed for E1, E2, E4, E5; formula for E3).
source "$(dirname "$0")/lib.sh"
budget=${1:-4}

say "budget check"
do_or_print make check-budget

say "smoke run: 5 one-page jobs, P, ${budget} GiB; must finish with no failed job"
smoke=$TRACES/e0_smoke.jsonl
mkdir -p "$TRACES"
[ -f "$smoke" ] || do_or_print "${SCHEDOCR[@]}" trace "$smoke" --mix mixed --each-page-once \
  --limit 5 --pages-per-s 0.5 --seed 0 >/dev/null
run e0 smoke_${budget}g 1 "${SCHEDOCR[@]}" replay "$smoke" --baseline P \
  --budget-gib "$budget"

for mix in mixed formula; do
  burst=$(make_trace e0_burst_$mix "$mix" 100 1 10)
  run e0 capacity_${mix}_${budget}g 1 "${SCHEDOCR[@]}" replay "$burst" --baseline P \
    --budget-gib "$budget"
done
report e0
echo "capacity per mix = the pages/s column of the capacity_* rows; pass it to e1-e5"

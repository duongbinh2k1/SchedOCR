#!/usr/bin/env bash
# E0, before any experiment (04-experiments §4.1): the budget check, a smoke run, then the
# capacity of P, from which every other script's load is chosen.
# Usage: scripts/e0.sh [budget-gib]   (default 4)
# Capacity = pages/s of P with every job queued at once (a burst trace), on the mixed mix;
# every experiment's load is a multiple of it.
source "$(dirname "$0")/lib.sh"
budget=${1:-4}
check_budgets "$budget"

say "smoke run: 5 one-page jobs, P, ${budget} GiB; must finish with no failed job"
smoke=$(make_trace e0_smoke --each-page-once --limit 5 --pages-per-s 0.5 --seed 0)
MUST_PASS=1 run e0 "smoke_${budget}g" 1 "$smoke" --policy P --budget-gib "$budget"

burst=$(make_trace e0_burst_mixed --pages-per-s 100 --seed 1 --jobs 10)
run e0 "capacity_mixed_${budget}g" 1 "$burst" --policy P --budget-gib "$budget"
report e0
echo "capacity = the pages/s column of the capacity_mixed row; pass it to e1-e3"

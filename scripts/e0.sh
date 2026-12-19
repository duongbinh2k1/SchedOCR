#!/usr/bin/env bash
# E0, before any experiment (04-experiments §4.1): the budget check, a smoke run, then the
# capacity of P, from which every other script's load is chosen.
# Usage: scripts/e0.sh [budget-gib]   (default 4)
# Capacity = pages/s of P with every job queued at once (a burst trace), on the mixed mix;
# every experiment's load is a multiple of it.
source "$(dirname "$0")/lib.sh"
budget=${1:-4}

say "budget check"
do_or_print make check-budget BUDGET_GIB="$budget"

say "smoke run: 5 one-page jobs, P, ${budget} GiB; must finish with no failed job"
smoke=$(trace_file "$TRACES/e0_smoke.jsonl" --mix mixed --each-page-once --limit 5 \
  --pages-per-s 0.5 --seed 0)
run e0 smoke_${budget}g 1 "${BENCH[@]}" replay "$smoke" --policy P \
  --budget-gib "$budget"
if [ -z "$DRY" ]; then
  verdict=$RUNS/e0/smoke_${budget}g_r1/verdict.json
  if ! grep -q '"ok": true' "$verdict" ||
    grep -q '"job_failed"' "$RUNS/e0/smoke_${budget}g_r1/events.jsonl"; then
    say "the smoke run failed (see $verdict); stopping"
    exit 1
  fi
fi

burst=$(make_trace e0_burst_mixed mixed 100 1 10)
run e0 capacity_mixed_${budget}g 1 "${BENCH[@]}" replay "$burst" --policy P \
  --budget-gib "$budget"
report e0
echo "capacity = the pages/s column of the capacity_mixed row; pass it to e1-e3"

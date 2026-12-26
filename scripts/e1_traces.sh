#!/usr/bin/env bash
# E1 on two more traces (H1, D-27): does P's gain over B1 depend on the documents drawn?
# Usage: PORT=8000 scripts/e1_traces.sh 0.275   (the capacity given to scripts/e1.sh)
# P and B1 at 8 and 4 GiB, once each (D-27 fixes one run, so REPEATS is not used); B1 first on
# one trace, P first on the other. Seeds 14 and 15 are the next after those of E1-E3 (11, 12,
# 13), fixed before any run. Load, jobs and page mix as in e1.sh.
# Runs go to results/runs/e1_traces/, the summary to results/e1_traces.txt, the CPU use of
# other programs meanwhile to results/e1_traces.cpu.log; those of e1.sh stay as they are.
source "$(dirname "$0")/lib.sh"
load=$(scale_load "${1:?usage: scripts/e1_traces.sh capacity}" 0.8)
seeds=(14 15)
declare -A order=([14]="B1 P" [15]="P B1")
budgets=(8 4)
for budget in "${budgets[@]}"; do
  say "budget check at ${budget} GiB"
  do_or_print make check-budget BUDGET_GIB="$budget"
done
if [ -z "$DRY" ]; then python3 scripts/other_cpu.py sample results/e1_traces.cpu.log $$ & fi
for seed in "${seeds[@]}"; do
  trace=$(make_trace "e1_mixed_l$(tag "$load")_s$seed" mixed "$load" "$seed")
  for budget in "${budgets[@]}"; do
    for system in ${order[$seed]}; do
      run e1_traces "${system}_${budget}g_s$seed" 1 "${BENCH[@]}" replay "$trace" \
        --policy "$system" --budget-gib "$budget"
    done
  done
done
if [ -z "$DRY" ]; then python3 scripts/other_cpu.py check results/e1_traces.cpu.log "${RAN[@]}" || true; fi
report e1_traces

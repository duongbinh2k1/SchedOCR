#!/usr/bin/env bash
# E1 on two more traces (H1, D-27): does P's gain over B1 depend on the documents drawn?
# Usage: scripts/e1_traces.sh capacity   (the one given to scripts/e1.sh)
# P and B1 at 8 and 4 GiB, once each (D-27 fixes one run, so REPEATS is not used); B1 first on
# one trace, P first on the other. Seeds 14 and 15 are the next after those of E1-E3 (11, 12,
# 13), fixed before any run. Load, jobs and page mix as in e1.sh.
source "$(dirname "$0")/lib.sh"
load=$(scale_load "${1:?usage: scripts/e1_traces.sh capacity}" 0.8)
declare -A order=([14]="B1 P" [15]="P B1")
check_budgets 8 4
for seed in 14 15; do
  trace=$(make_trace "e1_mixed_l$(tag "$load")_s$seed" --pages-per-s "$load" --seed "$seed" \
    --jobs 20)
  for budget in 8 4; do
    for system in ${order[$seed]}; do
      run e1_traces "${system}_${budget}g_s$seed" 1 "$trace" --policy "$system" \
        --budget-gib "$budget"
    done
  done
done
report e1_traces

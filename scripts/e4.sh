#!/usr/bin/env bash
# E4 (RQ3, H3): P vs P+length (length-aware batching of formulas), formula and mixed traces.
# Usage: scripts/e4.sh capacity-mixed capacity-formula [budget-gib]   (default 4)
# Needs the formula length model in the profile: it is fitted first from the formulas that
# the P runs of E1 and E3 logged (`schedocr fit-length --write`), so run those first.
source "$(dirname "$0")/lib.sh"
budget=${3:-4}
model=formula/pp-formulanet-plus-l
profile=configs/profiles/rtx5060ti_20261216.yaml
if ! grep -q "^  *output:" "$profile"; then
  fitted=$(ls -d "$RUNS"/e1/P_*/ "$RUNS"/e3/*_auto_*/ 2>/dev/null || true)
  [ -n "$fitted$DRY" ] || { echo "no E1/E3 P runs to fit the length model from"; exit 1; }
  say "fitting the length model of $model"
  do_or_print "${SCHEDOCR[@]}" fit-length $fitted --model "$model" --profile "$profile" --write
fi
declare -A capacity=([mixed]=$1 [formula]=$2)
for mix in formula mixed; do
  load=$(times "${capacity[$mix]}" 0.8)
  traces[$mix]=$(make_trace "e4_${mix}_l$(tag "$load")" "$mix" "$load" 14 15)
done
for r in $(seq 1 "$REPEATS"); do
  for mix in formula mixed; do
    for system in P P+length; do
      run e4 "${mix}_$(echo "$system" | tr 'A-Z+' 'a-z_')_${budget}g" "$r" "${SCHEDOCR[@]}" \
        replay "${traces[$mix]}" --baseline "$system" --budget-gib "$budget"
    done
  done
done
report e4

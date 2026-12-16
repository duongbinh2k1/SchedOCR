#!/usr/bin/env bash
# E3 (docs/04-experiments.md): one worker at 8 GiB vs two at 4 GiB with each placement,
# on three mixes. Usage: scripts/e3.sh [trace-suffix]   (default: j15_l02)
set -euo pipefail
suffix=${1:-j15_l02}
export LD_LIBRARY_PATH=/usr/lib/wsl/lib
for mix in formula mixed text; do
  trace=results/traces/e3_${mix}_${suffix}.jsonl
  for cell in "1 8 auto" "2 4 shared" "2 4 fixed" "2 4 auto"; do
    set -- $cell
    out=results/runs/e3_${mix}_w$1_$3
    .venv/bin/python -m schedocr.cli replay "$trace" --out "$out" --baseline P \
      --workers "$1" --budget-gib "$2" --set placement="$3" --overwrite >"$out.log" 2>&1 \
      || echo "$out: FAILED"
    echo "$out: $(tail -1 "$out.log")"
  done
done

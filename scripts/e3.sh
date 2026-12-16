#!/usr/bin/env bash
# E3 (docs/04-experiments.md): P with one worker vs several, each placement.
# Usage: scripts/e3.sh trace [repeat]
#   8 GiB as 1x8 and 2x4, then 12 GiB as 1x12, 2x6, 3x4, 4x3.
set -euo pipefail
trace=$1
repeat=${2:-1}
name=$(basename "$trace" .jsonl)
export LD_LIBRARY_PATH=/usr/lib/wsl/lib
run() {  # workers budget-gib placement
  out=results/runs/e3_${name}_${1}x$2_$3_r$repeat
  .venv/bin/python -m schedocr.cli replay "$trace" --out "$out" --baseline P \
    --workers "$1" --budget-gib "$2" --set placement="$3" --overwrite >"$out.log" 2>&1 \
    || echo "$out: FAILED"
  echo "$out: $(tail -1 "$out.log")"
}
run 1 8 shared
for p in shared fixed auto; do run 2 4 $p; done
run 1 12 shared
for cell in "2 6" "3 4" "4 3"; do
  for p in fixed auto; do run $cell $p; done
done

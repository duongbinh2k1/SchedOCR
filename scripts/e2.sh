#!/usr/bin/env bash
# E2 (docs/04-experiments.md): P with one mechanism reverted at a time.
# Usage: scripts/e2.sh trace budget-gib
set -euo pipefail
trace=$1
budget=$2
export LD_LIBRARY_PATH=/usr/lib/wsl/lib
name=$(basename "$trace" .jsonl)
for cell in "full -" "no_edf order=fifo" "no_memory batch=fixed" "no_lookahead residency=lru" \
  "no_recover oom=basic"; do
  set -- $cell
  out=results/runs/e2_${name}_$1_${budget}g
  args=()
  [ "$2" = - ] || args=(--set "$2")
  .venv/bin/python -m schedocr.cli replay "$trace" --out "$out" --baseline P \
    --budget-gib "$budget" "${args[@]}" --overwrite >"$out.log" 2>&1 || echo "$out: FAILED"
  echo "$out: $(tail -1 "$out.log")"
done

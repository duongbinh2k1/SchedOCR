#!/usr/bin/env bash
# E5 (docs/04-experiments.md): B2, P and P+admission across offered loads, one worker.
# Usage: scripts/e5.sh [budget-gib] [loads...]   (default: 4 GiB; 0.1 0.15 0.2 0.3 0.45)
set -euo pipefail
budget=${1:-4}
shift || true
loads=(${@:-0.1 0.15 0.2 0.3 0.45})
export LD_LIBRARY_PATH=/usr/lib/wsl/lib
for load in "${loads[@]}"; do
  tag=${load/./}
  trace=results/traces/e5_mixed_j15_l${tag}.jsonl
  [ -f "$trace" ] || .venv/bin/python -m schedocr.cli trace "$trace" --jobs 15 \
    --pages-per-s "$load" --mix mixed --seed 21
  for baseline in B2 P P+admission; do
    out=results/runs/e5_l${tag}_$(echo "$baseline" | tr 'A-Z+' 'a-z_')_${budget}g
    .venv/bin/python -m schedocr.cli replay "$trace" --out "$out" --baseline "$baseline" \
      --budget-gib "$budget" --overwrite >"$out.log" 2>&1 || echo "$out: FAILED"
    echo "$out: $(tail -1 "$out.log")"
  done
done

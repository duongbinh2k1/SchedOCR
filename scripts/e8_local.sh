#!/usr/bin/env bash
# Phase 2 on one machine: a dispatcher and N emulated nodes (one worker each) on one GPU.
# Usage: scripts/e8_local.sh trace out router nodes budget-gib [kill-node-after-s]
# With kill-node-after-s, the last node is killed that long after the trace starts.
set -euo pipefail
trace=$1 out=$2 router=$3 n=$4 budget=$5 kill_after=${6:-}
export LD_LIBRARY_PATH=/usr/lib/wsl/lib
address=tcp://127.0.0.1:5600
names=$(seq -s, -f "n%g" 1 "$n")
mkdir -p "$out"
.venv/bin/python -m schedocr.cli dispatch "$trace" --out "$out" --nodes "$names" \
  --router "$router" --bind tcp://127.0.0.1:5600 --overwrite >"$out/dispatch.log" 2>&1 &
dispatcher=$!
pids=()
for name in ${names//,/ }; do
  .venv/bin/python -m schedocr.cli node --name "$name" --dispatcher "$address" \
    --out "$out/$name" --budget-gib "$budget" --baseline P --overwrite >"$out/$name.log" 2>&1 &
  pids+=($!)
done
if [ -n "$kill_after" ]; then
  until grep -q "starting the trace" "$out/dispatch.log"; do sleep 1; done
  sleep "$kill_after"
  victim=${pids[-1]}
  pkill -KILL -P "$victim" || true  # its workers and assembly processes
  kill -KILL "$victim"
  echo "killed node n$n (pid $victim)"
fi
wait "$dispatcher"
for pid in "${pids[@]}"; do wait "$pid" || true; done
tail -1 "$out/dispatch.log"

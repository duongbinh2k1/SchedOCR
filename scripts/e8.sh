#!/usr/bin/env bash
# E8 (RQ5, H6): dispatcher routing rr / ll / state over 1, 2 and 4 nodes, plus the failure
# demo (one node killed mid-run). Nodes are emulated on this one GPU: each node is a separate
# process with its own planner and one worker of 3 GiB, talking to the dispatcher over TCP as
# on separate machines. Real machines run the same two commands (`schedocr node` on each GPU
# machine, `schedocr dispatch` on one); there is no deployment script for them yet (05-plan §5.4).
# Usage: scripts/e8.sh capacity   (P on the mixed mix at 3 GiB, from e0)
# Emulated nodes share one GPU, so n of them do not have n times the capacity: every n gets
# the same trace at 0.8 x capacity, and what changes is how the routers spread it. Scaling with
# the number of GPUs needs real machines.
source "$(dirname "$0")/lib.sh"
budget=3
address=tcp://127.0.0.1:5600

# cluster experiment config repeat trace router nodes [kill-after-s]
cluster() {
  local out=$RUNS/$1/$2_r$3 trace=$4 router=$5 n=$6 kill_after=${7:-}
  if [ -f "$out/metrics.json" ]; then say "$out: done already"; return; fi
  local names
  names=$(seq -s, -f "n%g" 1 "$n")
  if [ -n "$DRY" ]; then
    echo "  dispatch $trace --nodes $names --router $router; $n nodes; kill after ${kill_after:--}"
    return
  fi
  rm -rf "$out"
  mkdir -p "$out"
  say "$out: running"
  "${SCHEDOCR[@]}" dispatch "$trace" --out "$out" --nodes "$names" --router "$router" \
    --bind "$address" --overwrite >"$out/dispatch.log" 2>&1 &
  local dispatcher=$! pids=()
  for name in ${names//,/ }; do
    "${SCHEDOCR[@]}" node --name "$name" --dispatcher "$address" --out "$out/$name" \
      --budget-gib "$budget" --baseline P --overwrite >"$out/$name.log" 2>&1 &
    pids+=($!)
  done
  if [ -n "$kill_after" ]; then
    until grep -q "starting the trace" "$out/dispatch.log"; do sleep 1; done
    sleep "$kill_after"
    kill -KILL "${pids[-1]}"  # its workers and assembly processes exit by themselves
    say "$out: killed node n$n"
  fi
  wait "$dispatcher" || say "$out: dispatcher FAILED"
  for pid in "${pids[@]}"; do wait "$pid" || true; done
  "${SCHEDOCR[@]}" report "$out" >/dev/null || true
  say "$out: $(tail -1 "$out/dispatch.log")"
}

load=$(times "$1" 0.8)
trace=$(make_trace "e8_mixed_l$(tag "$load")" mixed "$load" 18)
for r in $(seq 1 "$REPEATS"); do
  for n in 1 2 4; do
    for router in rr ll state; do
      [ "$n" = 1 ] && [ "$router" != rr ] && continue  # one node: routing has no choice
      cluster e8 "n${n}_$router" "$r" "$trace" "$router" "$n"
    done
  done
  cluster e8 "n2_state_kill" "$r" "$trace" state 2 60
done
report e8

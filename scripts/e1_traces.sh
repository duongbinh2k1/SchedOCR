#!/usr/bin/env bash
# E1 on two more traces (H1, D-27): does P's gain over B1 depend on the documents drawn?
# Usage: scripts/e1_traces.sh 0.275   (the capacity given to scripts/e1.sh)
# P and B1 at 8 and 4 GiB, once each (D-27 fixes one run, so REPEATS is not used); B1 first on
# one trace, P first on the other. Seeds 14 and 15 are the next after those of E1-E3 (11, 12,
# 13), fixed before any run. Load, jobs and page mix as in e1.sh; /metrics is read every 5 s,
# as Prometheus read it during E1.
# Each run starts once other programs have left the CPU and the GPU for two minutes. One that
# they disturbed all the same (scripts/other_cpu.py) is kept under .disturbed/ and run again.
# Runs go to results/runs/e1_traces/, the summary to results/e1_traces.txt, the CPU use of
# other programs meanwhile to results/e1_traces.cpu.log; those of e1.sh stay as they are.
source "$(dirname "$0")/lib.sh"
load=$(scale_load "${1:?usage: scripts/e1_traces.sh capacity}" 0.8)
seeds=(14 15)
declare -A order=([14]="B1 P" [15]="P B1")
budgets=(8 4)
PORT=${PORT:-8000}
FREE_GPU_MIB=1000  # in use at most: the desktop (a run does not start above 1024)
log=results/e1_traces.cpu.log

wait_quiet() {
  [ -n "$DRY" ] && return
  say "waiting until the machine is quiet"
  while python3 scripts/other_cpu.py quiet $$; do
    # nvidia-smi can hang on WSL2: no answer in 30 s counts as not free
    [ "$(timeout 30 nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits || echo 999999)" \
      -lt $FREE_GPU_MIB ] && return
  done
}

before_try() { wait_quiet; }

wait_quiet
for budget in "${budgets[@]}"; do
  say "budget check at ${budget} GiB"
  do_or_print make check-budget BUDGET_GIB="$budget"
done
if [ -z "$DRY" ]; then
  mkdir -p "$(dirname $log)"
  python3 scripts/other_cpu.py sample $log $$ &
  sampler=$!
  if ! curl -s -m 2 -o /dev/null localhost:9090/-/ready; then  # no Prometheus: in its place
    while :; do curl -s -m 2 -o /dev/null "localhost:$PORT/metrics" || true; sleep 5; done &
    trap "kill $!" EXIT
  fi
fi
for seed in "${seeds[@]}"; do
  trace=$(make_trace "e1_mixed_l$(tag "$load")_s$seed" mixed "$load" "$seed")
  for budget in "${budgets[@]}"; do
    for system in ${order[$seed]}; do
      name=${system}_${budget}g_s$seed
      out=$RUNS/e1_traces/${name}_r1
      for ((k = 1; ; k++)); do
        run e1_traces "$name" 1 "${BENCH[@]}" replay "$trace" \
          --policy "$system" --budget-gib "$budget"
        [ -n "$DRY" ] && break
        if grep -q '"metrics_scrapes": 0' "$out/config.json"; then
          echo "$out: nothing read /metrics" >&2
          exit 1
        fi
        if ! kill -0 "$sampler" 2>/dev/null; then  # nothing can be said of this run
          echo "the CPU sampler stopped; start the script again" >&2
          exit 1
        fi
        python3 scripts/other_cpu.py check $log "$out" && break
        aside e1_traces "$out" .disturbed
        if [ "$k" -ge "$RUN_TRIES" ]; then
          echo "$out: disturbed $k times; start the script again when the machine is free" >&2
          exit 1
        fi
      done
    done
  done
done
report e1_traces

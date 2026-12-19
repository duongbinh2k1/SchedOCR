# Shared by the experiment scripts (docs/04-experiments.md). Source it; do not run it.
#
# Every script has the same shape:
#   - its traces are made here, from a fixed seed, so a first run and a rerun see the same input;
#   - each configuration runs once; REPEATS=n runs it n times, repeat by repeat, so slow drift
#     of the machine spreads over all configurations instead of falling on the last ones;
#   - each run starts its own server (`schedocr serve`) and replays the trace against it over
#     HTTP; results go to results/runs/<experiment>/<configuration>_r<k>;
#   - a run that has a verdict.json ended (reported or not) and is not run again, unless it
#     broke off (CRASHED), RETRY_UNREPORTED=1 and it is not reported (then it is kept under
#     .unreported/), or another command or other code made it, another trace say (kept under
#     .superseded/); a run left half done is cleared and run again, so an interrupted script
#     can simply be restarted;
#   - a stored trace must be what the generator makes now, or the script stops;
#   - at the end, `schedocr-bench report` over the experiment's runs goes to
#     results/<experiment>.txt (runs that are not reported are named there, with the reason).
# DRY=1 prints the commands instead of running them; PORT=8000 has every server listen where
# `make monitoring` (Prometheus, Grafana) looks.

set -euo pipefail
shopt -s inherit_errexit  # a failure inside $(...) stops the script too
cd "$(dirname "${BASH_SOURCE[0]}")/.."

export LD_LIBRARY_PATH=/usr/lib/wsl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
BENCH=(.venv/bin/python -m schedocr_bench.cli)
REPEATS=${REPEATS:-1}
DRY=${DRY:-}
PORT=${PORT:-}  # PORT=8000: the servers listen where `make monitoring` looks
TRACES=results/traces
RUNS=results/runs
# The code a run depends on: a change here makes earlier runs stale (provenance.py: the same)
CODE=(src configs scripts pyproject.toml)
RAN=()  # the runs this script asked for, done now or before: what report() reports

# Mixed traces: 70 % short jobs (1-2 pages), the rest 20-46 pages (about 11 pages a job).
JOBS=${JOBS:-20}
declare -A traces=()

say() { echo "[$(date +%H:%M:%S)] $*"; }

do_or_print() {
  if [ -n "$DRY" ]; then
    echo "  $*" >&2
  else
    "$@"
  fi
}

# trace_file path trace-args...: make the trace; a stored one must be the same file (a trace
# made by another version of the generator, or other arguments, stops the script).
trace_file() {
  local path=$1
  shift
  mkdir -p "$TRACES"
  if [ -n "$DRY" ]; then
    echo "  ${BENCH[*]} trace $path $*" >&2
    echo "$path"
    return
  fi
  "${BENCH[@]}" trace "$path.new" "$@" >/dev/null
  if [ -f "$path" ] && ! cmp -s "$path" "$path.new"; then
    rm -f "$path.new"
    echo "$path differs from what the generator makes now; move it away" >&2
    exit 1
  fi
  mv "$path.new" "$path"
  echo "$path"
}

# make_trace name mix pages-per-s seed [jobs]: a Poisson trace.
make_trace() {
  trace_file "$TRACES/$1.jsonl" --mix "$2" --pages-per-s "$3" --seed "$4" --jobs "${5:-$JOBS}"
}

# same_command dir command...: whether the run in dir was made by this command (from
# "replay" on: trace, preset, budget, switches) on the code checked out now (src/, configs/,
# scripts/, pyproject.toml; commits that change only docs do not count), so a
# run on another trace, or of other code, is not reused. A run made with uncommitted code
# changes is never reused; run() itself refuses to start one.
same_command() {
  CODE="${CODE[*]}" python3 - "$(git rev-parse HEAD)" "$@" <<'PY'
import json, os, sys
head, config, now = sys.argv[1], sys.argv[2] + "/config.json", sys.argv[3:]
try:
    recorded = json.load(open(config))
    argv = recorded["argv"]
except (OSError, ValueError, KeyError):
    sys.exit(1)  # no record of its command: not the same
import subprocess
CODE = os.environ["CODE"].split()
commit = recorded.get("commit")
if recorded.get("dirty"):
    sys.exit(1)  # made with uncommitted code changes: the code it ran is not known
if commit != head:
    if not commit or subprocess.run(
        ["git", "diff", "--quiet", commit, head, "--", *CODE], capture_output=True
    ).returncode != 0:
        sys.exit(1)  # other code, or a commit this checkout does not have
if "replay" not in argv:
    sys.exit(1)
def setting(args):  # what makes the run: neither where it goes nor the server's port
    args = list(args[args.index("replay"):])
    for option in ("--out", "--port"):
        while option in args:
            i = args.index(option)
            del args[i : i + 2]
    return args
sys.exit(0 if setting(argv) == setting(now) else 1)
PY
}

# run experiment config repeat command...: one run into results/runs/<experiment>/<config>_r<k>.
# The command gets --out appended. A failure is reported and the script goes on. A run with
# a verdict made by the same command on the same code is done, unless it broke off (CRASHED), or
# RETRY_UNREPORTED=1 and it is not reported. Otherwise an ended run is moved aside before
# the rerun, so it can still be checked: to results/runs/<experiment>/.unreported/ if it
# was not reported, to .superseded/ if another command (another trace, say) or other code
# (src, configs, scripts, pyproject.toml; or uncommitted changes) made it.
run() {
  local exp=$1 out=$RUNS/$1/$2_r$3 same=1
  shift 3
  RAN+=("$out")
  if [ -z "$DRY" ] && [ -n "$(git status --porcelain -- "${CODE[@]}")" ]; then
    echo "uncommitted changes to the code: commit them first, so each run names its code" >&2
    exit 1
  fi
  if [ -f "$out/verdict.json" ] && ! same_command "$out" "$@"; then same=; fi
  if [ -n "$same" ] && [ -f "$out/verdict.json" ] && ! grep -q '"CRASHED' "$out/verdict.json" &&
    { [ -z "${RETRY_UNREPORTED:-}" ] || grep -q '"ok": true' "$out/verdict.json"; }; then
    say "$out: done already"
    return
  fi
  if [ -n "$DRY" ]; then
    if [ -z "$same" ]; then echo "  (another command or other code made $out: it would be moved aside)"; fi
    echo "  $* --out $out${PORT:+ --port $PORT}"
    return
  fi
  if [ -f "$out/verdict.json" ] && ! grep -q '"CRASHED' "$out/verdict.json"; then
    # an ended run is kept, out of the experiment's runs
    local kept aside=.unreported
    if [ -z "$same" ]; then aside=.superseded; fi
    kept=$RUNS/$exp/$aside/$(basename "$out").$(date +%Y%m%dT%H%M%S)
    mkdir -p "$(dirname "$kept")"
    mv "$out" "$kept"
    if [ -f "$out.log" ]; then mv "$out.log" "$kept/run.log"; fi
  fi
  rm -rf "$out"
  mkdir -p "$(dirname "$out")"
  say "$out: running"
  if "$@" --out "$out" ${PORT:+--port "$PORT"} >"$out.log" 2>&1; then
    "${BENCH[@]}" report "$out" >/dev/null || true
    say "$out: $(tail -1 "$out.log")"
  else
    say "$out: FAILED (see $out.log)"
  fi
}

# report experiment: the metrics of the experiment's runs this script asked for (not those of
# configurations it no longer runs), to results/<experiment>.txt.
report() {
  [ -n "$DRY" ] && return
  local dirs=() d
  for d in "${RAN[@]}"; do
    [[ $d == "$RUNS/$1/"* ]] && [ -f "$d/config.json" ] && dirs+=("$d")
  done
  [ ${#dirs[@]} -gt 0 ] || return 0
  "${BENCH[@]}" report "${dirs[@]}" | tee "results/$1.txt"
}

# scale_load load factor: load x factor.
scale_load() { python3 -c "print(round($1 * $2, 4))"; }

# tag 0.15 -> 015, for names.
tag() { echo "${1/./}"; }

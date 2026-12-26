# Shared by the experiment scripts (docs/04-experiments.md). Source it; do not run it.
#
# Every script has the same shape:
#   - its traces are made here, from a fixed seed, so a first run and a rerun see the same input;
#   - each configuration runs once; REPEATS=n runs it n times, repeat by repeat, so slow drift
#     of the machine spreads over all configurations instead of falling on the last ones;
#   - each run starts its own server (`schedocr serve`) and replays the trace against it over
#     HTTP; results go to results/runs/<experiment>/<configuration>_r<k>;
#   - a run that has a verdict.json ended (reported or not) and is not run again, except:
#       * it broke off (CRASHED): run again at once, up to RUN_TRIES times in all (each try
#         kept under .crashed/); a run that breaks off on every try, or a GPU found busy at
#         two tries in a row, stops the script (the cause will not go away by itself);
#       * RETRY_UNREPORTED=1 and it is not reported: run again (the old one kept under
#         .unreported/);
#       * another command or other code made it, another trace say: run again (the old one
#         kept under .superseded/);
#     a run left half done is cleared and run again, so an interrupted script can simply be
#     restarted;
#   - a stored trace must be what the generator makes now, or the script stops;
#   - at the end, `schedocr-bench report` over the experiment's runs goes to
#     results/<experiment>.txt (runs that are not reported are named there, with the reason).
# DRY=1 prints the commands instead of running them; PORT=8000 has every server listen where
# `make monitoring` (Prometheus, Grafana) looks. Ctrl-C stops the script, not just its run.

set -euo pipefail
shopt -s inherit_errexit  # a failure inside $(...) stops the script too
INTERRUPTED=130  # Ctrl-C: the trap stops the script once the bench exits; run() also stops
# on the bench's own exit 130, for a SIGINT that reached the bench alone
trap 'echo "interrupted" >&2; exit $INTERRUPTED' INT
cd "$(dirname "${BASH_SOURCE[0]}")/.."

# this checkout's code, whatever checkout the environment was installed from (a git worktree
# may share the environment of another)
export PYTHONPATH=$PWD/src${PYTHONPATH:+:$PYTHONPATH}
export LD_LIBRARY_PATH=/usr/lib/wsl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
BENCH=(.venv/bin/python -m schedocr_bench.cli)
REPEATS=${REPEATS:-1}
# DRY and RETRY_UNREPORTED are on when set to anything but 0
on() { case "${1:-0}" in 0) ;; *) echo 1 ;; esac; }
DRY=$(on "${DRY:-}")
RETRY_UNREPORTED=$(on "${RETRY_UNREPORTED:-}")
PORT=${PORT:-}  # PORT=8000: the servers listen where `make monitoring` looks
TRACES=results/traces
RUNS=results/runs
RUN_TRIES=${RUN_TRIES:-3}  # tries of a run that breaks off (CRASHED)
# The code a run depends on (a change there makes earlier runs stale): the one list, CODE in
# src/schedocr_bench/provenance.py, read without importing anything
mapfile -t CODE < <(python3 - <<'PY'
import ast, pathlib
tree = ast.parse(pathlib.Path("src/schedocr_bench/provenance.py").read_text(encoding="utf-8"))
for node in tree.body:
    if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "CODE" for t in node.targets):
        print(*(p.removeprefix(":/") for p in ast.literal_eval(node.value)), sep="\n")
PY
)
if [ ${#CODE[@]} -eq 0 ]; then
  echo "no CODE list in src/schedocr_bench/provenance.py" >&2
  exit 1
fi
RAN=()  # the runs this script asked for, done now or before: what report() reports
GPU_BUSY=0  # tries in a row that broke off on a busy GPU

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
  if [ -n "$DRY" ]; then
    echo "  ${BENCH[*]} trace $path $*" >&2
    echo "$path"
    return
  fi
  mkdir -p "$TRACES"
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

# before_try: called before each try of a run; a script may define its own after sourcing this.
before_try() { :; }

crashed() { [ -f "$1/verdict.json" ] && grep -q '"CRASHED' "$1/verdict.json"; }

# aside experiment run where: keep an ended run out of the experiment's runs, with its log,
# under results/runs/<experiment>/<where>/, so it can still be checked.
aside() {
  local kept
  kept=$RUNS/$1/$3/$(basename "$2").$(date +%Y%m%dT%H%M%S.%N)
  mkdir -p "$(dirname "$kept")"
  mv "$2" "$kept"
  if [ -f "$2.log" ]; then mv "$2.log" "$kept/run.log"; fi
}

# run experiment config repeat command...: one run into results/runs/<experiment>/<config>_r<k>.
# The command gets --out appended. A failure is reported and the script goes on. A run with
# a verdict made by the same command on the same code is done, unless it broke off (CRASHED), or
# RETRY_UNREPORTED=1 and it is not reported. Otherwise an ended run is moved aside before
# the rerun: to results/runs/<experiment>/.crashed/ if it broke off, .unreported/ if it was
# not reported, .superseded/ if another command (another trace, say) or other code (src,
# configs, scripts, pyproject.toml; or uncommitted changes) made it. A run that breaks off
# is tried again at once, RUN_TRIES times in all; one that breaks off on every try, or a busy
# GPU (another process holds it) found at two tries in a row, stops the script, as does Ctrl-C.
run() {
  local exp=$1 out=$RUNS/$1/$2_r$3 same=1 try status
  shift 3
  RAN+=("$out")
  if [ -z "$DRY" ] && [ -n "$(git status --porcelain -- "${CODE[@]}")" ]; then
    echo "uncommitted changes to the code: commit them first, so each run names its code" >&2
    exit 1
  fi
  if [ -f "$out/verdict.json" ] && ! same_command "$out" "$@"; then same=; fi
  if [ -n "$same" ] && [ -f "$out/verdict.json" ] && ! crashed "$out" &&
    { [ -z "${RETRY_UNREPORTED:-}" ] || grep -q '"ok": true' "$out/verdict.json"; }; then
    say "$out: done already"
    return
  fi
  if [ -n "$DRY" ]; then
    if [ -z "$same" ]; then echo "  (another command or other code made $out: it would be moved aside)"; fi
    echo "  $* --out $out${PORT:+ --port $PORT}"
    return
  fi
  if [ -f "$out/verdict.json" ] && ! crashed "$out"; then
    if [ -z "$same" ]; then aside "$exp" "$out" .superseded; else aside "$exp" "$out" .unreported; fi
  fi
  for ((try = 1; try <= RUN_TRIES; try++)); do
    if crashed "$out"; then aside "$exp" "$out" .crashed; fi
    rm -rf "$out"  # left half done
    mkdir -p "$(dirname "$out")"
    before_try
    say "$out: running$([ "$try" -gt 1 ] && echo " (try $try of $RUN_TRIES)")"
    status=0
    "$@" --out "$out" ${PORT:+--port "$PORT"} >"$out.log" 2>&1 || status=$?
    if [ "$status" -eq "$INTERRUPTED" ]; then
      echo "$out: interrupted" >&2
      exit "$INTERRUPTED"
    fi
    if ! crashed "$out"; then
      GPU_BUSY=0
      if [ "$status" -eq 0 ]; then
        "${BENCH[@]}" report "$out" >/dev/null || true
        say "$out: $(tail -1 "$out.log")"
      else
        say "$out: FAILED (exit $status, see $out.log)"
      fi
      return
    fi
    if grep -q 'the GPU is busy' "$out/verdict.json"; then
      GPU_BUSY=$((GPU_BUSY + 1))
      if [ "$GPU_BUSY" -ge 2 ]; then
        echo "$out: the GPU stays busy (another process holds it); free it, then start the script again" >&2
        exit 1
      fi
    else
      GPU_BUSY=0
    fi
    say "$out: CRASHED: $(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["problems"][0])' "$out/verdict.json") (see $out.log)"
  done
  echo "$out: broke off on every one of $RUN_TRIES tries; fix the cause, then start the script again" >&2
  exit 1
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

"""scripts/lib.sh: which earlier runs the experiment scripts reuse."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from subprocess import CompletedProcess
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[2]
LIB = ROOT / "scripts" / "lib.sh"
PROVENANCE = Path("src") / "schedocr_bench" / "provenance.py"
REPLAY = ["replay", "results/traces/e1_l02424.jsonl", "--policy", "P", "--budget-gib", "4"]


HEAD = subprocess.run(
    ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True, cwd=LIB.parent
).stdout.strip()


def same(run: Path, *command: str) -> bool:
    script = f'source "{LIB}"; same_command "$@"'
    done = subprocess.run(["bash", "-c", script, "lib", str(run), *command], capture_output=True)
    return done.returncode == 0


@pytest.mark.parametrize(
    ("recorded", "expected", "commit"),
    [
        (["cli.py", *REPLAY, "--out", "x"], True, HEAD),  # its --out does not matter
        (["cli.py", *REPLAY, "--out", "x", "--port", "8000"], True, HEAD),  # nor its port
        (["cli.py", *REPLAY, "--out", "x"], False, "0" * 40),  # older code
        (["cli.py", *REPLAY[:1], "results/traces/e1_l024.jsonl", *REPLAY[2:]], False, HEAD),
        (["cli.py", *REPLAY, "--set", "order=fifo"], False, HEAD),
        (["cli.py", "trace"], False, HEAD),  # not a replay
        (None, False, HEAD),  # no record
    ],
)
def test_a_run_is_reused_only_if_the_same_command_made_it(
    tmp_path: Path, recorded: list[str] | None, expected: bool, commit: str
) -> None:
    if recorded is not None:
        (tmp_path / "config.json").write_text(json.dumps({"argv": recorded, "commit": commit}))
    assert same(tmp_path, ".venv/bin/python", "-m", "schedocr_bench.cli", *REPLAY) is expected


def make_repo(repo: Path) -> list[str]:
    """A repository with the experiment library and the list of code paths it reads; its
    git command."""
    for path in (Path("scripts") / "lib.sh", PROVENANCE):
        (repo / path).parent.mkdir(parents=True, exist_ok=True)
        (repo / path).write_text((ROOT / path).read_text())
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run([*git, "add", "-A"], check=True)
    subprocess.run([*git, "commit", "-qm", "lib"], check=True)
    return git


def test_the_code_paths_are_those_provenance_records() -> None:
    from schedocr_bench.provenance import CODE

    listed = subprocess.run(
        ["bash", "-c", f'source "{LIB}"; printf "%s\\n" "${{CODE[@]}}"'],
        capture_output=True, text=True, check=True,
    ).stdout.split()  # fmt: skip
    assert listed == [p.removeprefix(":/") for p in CODE] and "src" in listed


def test_a_commit_that_changes_only_docs_keeps_the_runs(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    git = make_repo(repo)
    (repo / "docs").mkdir()

    def commit(path: str, text: str) -> str:
        (repo / path).write_text(text)
        subprocess.run([*git, "add", "-A"], check=True)
        subprocess.run([*git, "commit", "-qm", path], check=True)
        out = subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True)
        return out.stdout.strip()

    first = commit("src/a.py", "x = 1\n")
    run = tmp_path / "run"
    run.mkdir()
    (run / "config.json").write_text(json.dumps({"argv": ["cli.py", *REPLAY], "commit": first}))

    def same_here() -> bool:
        script = f'source "{repo}/scripts/lib.sh"; same_command "$@"'
        args = ["bash", "-c", script, "lib", str(run), "python", *REPLAY]
        return subprocess.run(args, capture_output=True).returncode == 0

    commit("docs/notes.md", "results\n")
    assert same_here()  # docs only: the run stands
    record = json.loads((run / "config.json").read_text())
    (run / "config.json").write_text(json.dumps({**record, "dirty": True}))
    assert not same_here()  # made with uncommitted changes: unknown code
    (run / "config.json").write_text(json.dumps(record))
    commit("src/a.py", "x = 2\n")
    assert not same_here()  # other code: run again


def test_a_run_does_not_start_on_uncommitted_code(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    make_repo(repo)

    def run_once() -> subprocess.CompletedProcess[str]:
        script = f'source "{repo}/scripts/lib.sh"; run e0 x 1 true'
        return subprocess.run(["bash", "-c", script], capture_output=True, text=True)

    (repo / "docs").mkdir()
    (repo / "docs" / "notes.md").write_text("draft\n")
    assert run_once().returncode == 0  # docs do not hold a run back
    (repo / "scripts" / "e9.sh").write_text("# new\n")
    done = run_once()
    assert done.returncode == 1 and "uncommitted changes to the code" in done.stderr


# --- run() and report() with a stand-in for the bench ----------------------------------

FAKE = """#!/bin/bash
# a stand-in for `schedocr-bench replay`: each call takes the next verdict from $PLAN
out=
for ((i = 1; i <= $#; i++)); do [ "${!i}" = --out ] && j=$((i + 1)) && out=${!j}; done
mkdir -p "$out"
echo "$*" >> "$CALLS"
python3 - "$out" "$@" <<'PY'
import json, os, subprocess, sys
out, argv = sys.argv[1], sys.argv[2:]
head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
config = {"argv": ["cli.py", *argv], "commit": head, "metrics_scrapes": 9}
json.dump(config, open(out + "/config.json", "w"))
plan = open(os.environ["PLAN"]).read().splitlines()
open(os.environ["PLAN"], "w").write("\\n".join(plan[1:]))
if plan[0] == "Ctrl-C":
    sys.exit(130)  # as typer exits on KeyboardInterrupt: the bench handled the signal
problems = [] if plan[0] == "ok" else [plan[0]]
json.dump({"ok": not problems, "problems": problems}, open(out + "/verdict.json", "w"))
print("one line of the run's log")
PY
status=$?
[ "$status" -eq 0 ] || exit "$status"
grep -q '"CRASHED' "$out/verdict.json" && exit 1  # as the bench does without an event log
exit 0
"""


class Bench:
    def __init__(self, tmp_path: Path) -> None:
        self.repo = tmp_path / "repo"
        make_repo(self.repo)
        self.fake = tmp_path / "fake.sh"
        self.fake.write_text(FAKE)
        self.fake.chmod(0o755)
        self.plan = tmp_path / "plan"
        self.calls = tmp_path / "calls"
        self.calls.touch()
        self.runs = self.repo / "results" / "runs" / "e9"

    def run(
        self, *plan: str, env: dict[str, str] | None = None, then: str = ""
    ) -> CompletedProcess[str]:
        self.plan.write_text("\n".join(plan))
        script = (
            f'source "{self.repo}/scripts/lib.sh"; BENCH=(true); '
            f'run e9 c 1 "{self.fake}" replay t.jsonl; {then}'
        )
        environ = {**os.environ, "PLAN": str(self.plan), "CALLS": str(self.calls), **(env or {})}
        return subprocess.run(["bash", "-c", script], capture_output=True, text=True, env=environ)

    @property
    def tries(self) -> int:
        return len(self.calls.read_text().splitlines())

    def verdict(self) -> dict:  # type: ignore[type-arg]
        return json.loads((self.runs / "c_r1" / "verdict.json").read_text())  # type: ignore[no-any-return]

    def kept(self, where: str) -> list[Path]:
        return sorted((self.runs / where).glob("c_r1.*")) if (self.runs / where).exists() else []


def test_a_run_that_breaks_off_is_tried_again_and_kept_aside(tmp_path: Path) -> None:
    bench = Bench(tmp_path)
    done = bench.run("CRASHED: the server died", "ok")
    assert done.returncode == 0 and bench.tries == 2 and bench.verdict()["ok"]
    [crashed] = bench.kept(".crashed")
    assert json.loads((crashed / "verdict.json").read_text())["problems"][0].startswith("CRASHED")
    assert (crashed / "run.log").exists()


def test_a_run_that_keeps_breaking_off_stops_the_script_after_run_tries(tmp_path: Path) -> None:
    bench = Bench(tmp_path)
    done = bench.run(*["CRASHED: the server died"] * 4, then="echo went on")
    assert done.returncode == 1 and bench.tries == 3 and len(bench.kept(".crashed")) == 2
    assert "broke off on every one of 3 tries" in done.stderr and "went on" not in done.stdout
    # the next start of the script tries it again
    bench.run("ok")
    assert bench.tries == 4 and bench.verdict()["ok"] and len(bench.kept(".crashed")) == 3


def test_a_gpu_that_stays_busy_stops_the_script(tmp_path: Path) -> None:
    bench = Bench(tmp_path)
    busy = "CRASHED: GpuBusyError('the GPU is busy: processes use 2048 MiB after 30 s')"
    done = bench.run(busy, busy, "ok", then="echo went on")
    assert done.returncode == 1 and bench.tries == 2
    assert "the GPU stays busy" in done.stderr and "went on" not in done.stdout


def test_ctrl_c_stops_the_script_not_just_its_run(tmp_path: Path) -> None:
    bench = Bench(tmp_path)
    done = bench.run("Ctrl-C", "ok", then='run e9 d 1 "$FAKE" replay t.jsonl; echo went on',
                     env={"FAKE": str(bench.fake)})  # fmt: skip
    assert done.returncode == 130 and bench.tries == 1
    assert "interrupted" in done.stderr and "went on" not in done.stdout


def test_a_run_that_breaks_off_is_reported_as_such_not_as_failed(tmp_path: Path) -> None:
    bench = Bench(tmp_path)
    done = bench.run("CRASHED: the server died", "ok")
    assert "FAILED" not in done.stdout and "CRASHED: the server died" in done.stdout


def test_a_run_done_already_is_not_run_again(tmp_path: Path) -> None:
    bench = Bench(tmp_path)
    bench.run("ok")
    done = bench.run("ok")
    assert bench.tries == 1 and "done already" in done.stdout


def test_an_unreported_run_is_run_again_only_if_asked_and_kept_aside(tmp_path: Path) -> None:
    bench = Bench(tmp_path)
    bench.run("failed the memory check (memory.json)")
    bench.run("ok")
    assert bench.tries == 1  # it ended: not run again
    bench.run("ok", env={"RETRY_UNREPORTED": "0"})
    assert bench.tries == 1  # 0 is off
    bench.run("ok", env={"RETRY_UNREPORTED": "1"})
    assert bench.tries == 2 and bench.verdict()["ok"] and len(bench.kept(".unreported")) == 1


def test_a_run_of_other_code_is_superseded_with_its_log(tmp_path: Path) -> None:
    bench = Bench(tmp_path)
    bench.run("ok")
    config = bench.runs / "c_r1" / "config.json"
    config.write_text(json.dumps({**json.loads(config.read_text()), "commit": "0" * 40}))
    bench.run("ok")
    assert bench.tries == 2
    [old] = bench.kept(".superseded")
    assert (old / "run.log").read_text().strip() == "one line of the run's log"


def test_a_run_left_half_done_is_cleared(tmp_path: Path) -> None:
    bench = Bench(tmp_path)
    (bench.runs / "c_r1").mkdir(parents=True)
    (bench.runs / "c_r1" / "events.jsonl").write_text("{}\n")  # no verdict: it never ended
    bench.run("ok")
    assert bench.tries == 1 and not (bench.runs / "c_r1" / "events.jsonl").exists()


def test_a_script_can_wait_before_each_try(tmp_path: Path) -> None:
    bench = Bench(tmp_path)
    bench.plan.write_text("CRASHED: the server died\nok")
    script = (
        f'source "{bench.repo}/scripts/lib.sh"; BENCH=(true); before_try() {{ echo waited; }}; '
        f'for i in 1 2; do run e9 c 1 "{bench.fake}" replay t.jsonl; done'
    )
    environ = {**os.environ, "PLAN": str(bench.plan), "CALLS": str(bench.calls)}
    done = subprocess.run(["bash", "-c", script], capture_output=True, text=True, env=environ)
    # before the retry too, and not for the run that is done already
    assert bench.tries == 2 and done.stdout.count("waited") == 2 and "done already" in done.stdout


def test_a_script_runs_the_code_of_its_own_checkout(tmp_path: Path) -> None:
    # the environment may have been installed from another checkout (that of these tests)
    repo = tmp_path / "repo"
    make_repo(repo)
    (repo / "src" / "schedocr_bench" / "__init__.py").touch()
    where = "import schedocr_bench; print(schedocr_bench.__file__)"
    script = f'source "{repo}/scripts/lib.sh"; "{sys.executable}" -c "{where}"'
    done = subprocess.run(["bash", "-c", script], capture_output=True, text=True, check=True)
    assert Path(done.stdout.strip()).is_relative_to(repo)


def test_a_stored_trace_the_generator_no_longer_makes_stops_the_script(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    make_repo(repo)
    generator = tmp_path / "generator.sh"  # writes $MADE, whatever its arguments
    generator.write_text('#!/bin/bash\necho "$MADE" > "$2"\n')
    generator.chmod(0o755)
    script = (
        f'source "{repo}/scripts/lib.sh"; BENCH=("{generator}"); t=$(make_trace t mixed 0.2 1); '
        'echo "got $t"'
    )

    def make(made: str) -> CompletedProcess[str]:
        env = {**os.environ, "MADE": made}
        return subprocess.run(["bash", "-c", script], capture_output=True, text=True, env=env)

    assert "got results/traces/t.jsonl" in make("one").stdout
    assert make("one").returncode == 0  # made again, the same
    other = make("two")
    assert other.returncode == 1 and "differs from what the generator makes" in other.stderr
    assert "got" not in other.stdout
    assert (repo / "results" / "traces" / "t.jsonl").read_text() == "one\n"


# --- scripts/e1_traces.sh, everything it calls replaced by a stand-in --------------------

BENCH_PYTHON = """#!/bin/bash
# .venv/bin/python -m schedocr_bench.cli COMMAND ...
shift 2
case $1 in
  trace) echo trace > "$2" ;;
  replay) shift; exec "$FAKE" replay "$@" ;;
  report) echo "report ${@:2}" ;;
esac
"""
OTHER_CPU = """
import os, sys, time
with open(os.environ["CALLS"], "a") as f:
    print("cpu", *sys.argv[1:2], file=f)
if sys.argv[1] == "sample":  # until the script ends, like the real one
    with open(sys.argv[2], "a"):
        while os.environ.get("SAMPLER") != "dies" and os.getppid() == int(sys.argv[3]):
            time.sleep(0.05)
if sys.argv[1] == "check":  # one answer a check, from $CHECKS
    left = open(os.environ["CHECKS"]).read().split()
    open(os.environ["CHECKS"], "w").write(" ".join(left[1:]))
    sys.exit(left[:1] == ["disturbed"])
"""


def _e1_traces(tmp_path: Path, checks: str, **env: str) -> tuple[CompletedProcess[str], Path]:
    repo = tmp_path / "repo"
    if not repo.exists():
        git = make_repo(repo)
        (repo / "scripts" / "e1_traces.sh").write_text(
            (ROOT / "scripts" / "e1_traces.sh").read_text()
        )
        (repo / "scripts" / "other_cpu.py").write_text(OTHER_CPU)
        subprocess.run([*git, "add", "-A"], check=True)
        subprocess.run([*git, "commit", "-qm", "e1"], check=True)
        bin_dir = tmp_path / "bin"
        (repo / ".venv" / "bin").mkdir(parents=True)
        bin_dir.mkdir()
        for path, text in (
            (repo / ".venv" / "bin" / "python", BENCH_PYTHON),
            (tmp_path / "fake.sh", FAKE),
            (bin_dir / "nvidia-smi", "#!/bin/bash\necho 500\n"),
            (bin_dir / "make", "#!/bin/bash\n"),
            (bin_dir / "curl", "#!/bin/bash\nsleep 0.3\n"),  # the real one takes a while too
        ):
            path.write_text(text)
            path.chmod(0o755)
    (tmp_path / "plan").write_text("\n".join(["ok"] * 20))
    (tmp_path / "checks").write_text(checks)
    environ = {
        **os.environ, "PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}",
        "PLAN": str(tmp_path / "plan"), "CALLS": str(tmp_path / "calls"),
        "CHECKS": str(tmp_path / "checks"), "FAKE": str(tmp_path / "fake.sh"), **env,
    }  # fmt: skip
    script = ["bash", str(repo / "scripts" / "e1_traces.sh"), "0.275"]
    done = subprocess.run(script, capture_output=True, text=True, env=environ, timeout=60)
    return done, repo / "results" / "runs" / "e1_traces"


def _replays(tmp_path: Path) -> list[str]:
    calls = (tmp_path / "calls").read_text().splitlines()
    return [c.split("--out ")[1].split()[0].split("/")[-1] for c in calls if "--out" in c]


def test_e1_on_two_more_traces_runs_each_system_once_in_the_order_set(tmp_path: Path) -> None:
    done, _ = _e1_traces(tmp_path, "")
    assert done.returncode == 0, done.stderr
    names = [
        "B1_8g_s14_r1", "P_8g_s14_r1", "B1_4g_s14_r1", "P_4g_s14_r1",
        "P_8g_s15_r1", "B1_8g_s15_r1", "P_4g_s15_r1", "B1_4g_s15_r1",
    ]  # fmt: skip
    assert _replays(tmp_path) == names
    calls = (tmp_path / "calls").read_text().splitlines()
    # the machine was quiet before the budget check and before every run
    assert calls.count("cpu quiet") == 9 and calls.count("cpu check") == 8
    assert done.stdout.splitlines()[-1].split() == [
        "report",
        *(str(Path("results/runs/e1_traces") / n) for n in names),
    ]
    # started again, there is nothing left to run
    done, _ = _e1_traces(tmp_path, "")
    assert done.returncode == 0 and len(_replays(tmp_path)) == 8


def test_a_disturbed_run_is_kept_aside_and_run_again(tmp_path: Path) -> None:
    done, runs = _e1_traces(tmp_path, "ok disturbed ok")
    assert done.returncode == 0, done.stderr
    assert _replays(tmp_path)[:4] == ["B1_8g_s14_r1", "P_8g_s14_r1", "P_8g_s14_r1", "B1_4g_s14_r1"]
    [kept] = (runs / ".disturbed").iterdir()
    assert kept.name.startswith("P_8g_s14_r1.") and (runs / "P_8g_s14_r1" / "verdict.json").exists()


def test_a_run_disturbed_at_every_try_stops_the_script(tmp_path: Path) -> None:
    done, _ = _e1_traces(tmp_path, "disturbed " * 9)
    assert done.returncode == 1 and "disturbed 3 times" in done.stderr
    assert _replays(tmp_path) == ["B1_8g_s14_r1"] * 3


def test_a_sampler_that_died_stops_the_script_and_throws_no_run_away(tmp_path: Path) -> None:
    done, runs = _e1_traces(tmp_path, "", SAMPLER="dies")
    assert done.returncode == 1 and "the CPU sampler stopped" in done.stderr
    assert _replays(tmp_path) == ["B1_8g_s14_r1"] and not (runs / ".disturbed").exists()


def test_report_names_only_the_runs_the_script_asked_for(tmp_path: Path) -> None:
    bench = Bench(tmp_path)
    other = bench.runs / "old_r1"
    other.mkdir(parents=True)
    (other / "config.json").write_text("{}")
    bench.plan.write_text("ok")
    script = (
        f'source "{bench.repo}/scripts/lib.sh"; run e9 c 1 "{bench.fake}" replay t.jsonl; '
        "BENCH=(echo); report e9"
    )
    environ = {**os.environ, "PLAN": str(bench.plan), "CALLS": str(bench.calls)}
    done = subprocess.run(["bash", "-c", script], capture_output=True, text=True, env=environ)
    assert done.stdout.splitlines()[-1] == "report results/runs/e9/c_r1"


def test_a_dataset_image_cannot_be_written_outside_its_folder(tmp_path: Path) -> None:
    spec = importlib.util.spec_from_file_location("fetch", ROOT / "scripts" / "fetch_dataset.py")
    assert spec is not None and spec.loader is not None
    fetch = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fetch)
    assert fetch.image_path(tmp_path, "a/b.jpg") == (tmp_path / "images" / "a" / "b.jpg").resolve()
    for name in ("../x.jpg", "/etc/x.jpg", "a/../../x.jpg", "", ".", "a/.."):
        with pytest.raises(ValueError, match="outside"):
            fetch.image_path(tmp_path, name)


def _other_cpu() -> ModuleType:
    spec = importlib.util.spec_from_file_location("other_cpu", ROOT / "scripts" / "other_cpu.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_a_run_disturbed_by_other_programs_is_told_from_the_log(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    other_cpu = _other_cpu()
    log = tmp_path / "cpu.log"
    # 1000-1100 quiet, 1100-1200 busy, 1200-1300 quiet; nothing sampled after
    log.write_text("1000 1100 0.4\n1100 1200 2.1\n1200 1300 1.9\n")

    def run(name: str, start: float, end: float) -> Path:
        path = tmp_path / name
        path.mkdir()
        for file, at in (("nvidia-smi.before.txt", start), ("events.jsonl", end)):
            (path / file).write_text("")
            os.utime(path / file, (at, at))
        return path

    # 50 s busy; 70 s busy; quiet but mostly not sampled
    runs = [run("a", 1000, 1150), run("b", 1000, 1170), run("c", 1250, 1500)]
    assert other_cpu.check(log, runs) == 1
    a, b, c = capsys.readouterr().out.splitlines()
    assert a.endswith("ok") and b.endswith("RUN AGAIN") and c.endswith("RUN AGAIN")
    assert other_cpu.check(log, runs[:1]) == 0
    # one that broke off has no events, and does not hide the next
    (runs[0] / "events.jsonl").unlink()
    assert other_cpu.check(log, runs[:2]) == 1
    assert "no events.jsonl: RUN AGAIN" in (out := capsys.readouterr().out) and "b: others" in out


def test_idle_time_is_not_use(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    stat = tmp_path / "stat"  # user nice system idle iowait irq softirq steal guest guest_nice
    stat.write_text("cpu  1 2 4 8 16 32 64 128 256 512\ncpu0 9 9 9 9 9 9 9 9 9 9\n")
    other_cpu = _other_cpu()
    monkeypatch.setattr(other_cpu, "Path", lambda path: {"/proc/stat": stat}[path])
    assert other_cpu.machine_ticks() == 1 + 2 + 4 + 32 + 64


def test_the_machine_is_quiet_after_two_minutes_without_other_programs() -> None:
    use = [0.1] * 11 + [9.0] + [0.1] * 20  # 110 s quiet, a disturbance, then quiet
    samples = iter([(10.0 * i, 10.0 * i + 10, cores) for i, cores in enumerate(use)])
    _other_cpu().wait_until_quiet(samples)
    assert len(list(samples)) == 8  # it took 12 more after the disturbance


def test_a_program_s_own_cpu_time_includes_children_that_ended() -> None:
    other_cpu = _other_cpu()
    burn = "import time\nwhile time.process_time() < 0.5: pass"
    before = other_cpu.tree_ticks(os.getpid())
    subprocess.run([sys.executable, "-c", burn], check=True)
    used = other_cpu.tree_ticks(os.getpid()) - before
    assert used >= 0.4 * os.sysconf("SC_CLK_TCK")  # the kernel's count is a few ticks off
    assert other_cpu.tree_ticks(2**30) is None
    ended = subprocess.Popen(["true"])
    os.waitid(os.P_PID, ended.pid, os.WEXITED | os.WNOWAIT)  # ended, and not reaped
    assert other_cpu.tree_ticks(ended.pid) is None
    ended.wait()

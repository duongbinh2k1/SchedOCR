"""One run of an experiment: when it is kept, made again, or given up (``attempt``)."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
from collections.abc import Callable, Sequence
from pathlib import Path

import pytest

from schedocr_bench import provenance
from schedocr_bench.attempt import Rerun, StopError, attempt, one_at_a_time

REPLAY = ["results/traces/t.jsonl", "--policy", "P", "--budget-gib", "4"]
CRASHED = "the run broke off: RuntimeError('the server died')"
UNREPORTED = "failed the memory check (memory.json)"
DISTURBED = "disturbed by other programs"

# in place of `schedocr-bench`: each call does the next line of $PLAN
BENCH = """
import json, sys
from pathlib import Path
plan, calls, commit = map(Path, sys.argv[1:4])
argv = sys.argv[4:]
calls.write_text(calls.read_text() + " ".join(argv) + "\\n")
now, _, later = plan.read_text().partition("\\n")
plan.write_text(later)
if now == "Ctrl-C":
    sys.exit(130)  # as typer exits on KeyboardInterrupt
if now == "no such option":
    sys.exit("no such option")
out = Path(argv[argv.index("--out") + 1])
out.mkdir()
config = {"argv": ["cli.py", *argv], "commit": commit.name, "dirty": False}
(out / "config.json").write_text(json.dumps(config))
problems = [] if now == "ok" else [now]
verdict = {"ok": not problems, "problems": problems, "broke_off": "broke off" in now}
(out / "verdict.json").write_text(json.dumps(verdict))
(out / "cpu.json").write_text(json.dumps({"ok": "disturbed" not in now}))
print("the last line of its log")
"""


class Bench:
    def __init__(self, tmp_path: Path) -> None:
        self.repo = tmp_path / "repo"
        (self.repo / "src").mkdir(parents=True)
        subprocess.run(["git", "init", "-q", str(self.repo)], check=True)
        self.commit("src/a.py", "x = 1\n")
        self.script = tmp_path / "bench.py"
        self.script.write_text(BENCH)
        self.plan, self.calls = tmp_path / "plan", tmp_path / "calls"
        self.calls.touch()
        self.out = tmp_path / "runs" / "e9" / "c_r1"
        self.said: list[str] = []
        self.waits = 0
        self.meanwhile: Callable[[], object] = lambda: None  # what happens while it waits

    def commit(self, path: str, text: str) -> None:
        (self.repo / path).parent.mkdir(exist_ok=True)
        (self.repo / path).write_text(text)
        git = ["git", "-C", str(self.repo), "-c", "user.name=t", "-c", "user.email=t@t"]
        subprocess.run([*git, "add", "-A"], check=True)
        subprocess.run([*git, "commit", "-qm", path], check=True)
        head = subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True)
        self.head = head.stdout.strip()

    def _wait(self) -> None:
        self.waits += 1
        self.meanwhile()

    def attempt(
        self,
        *plan: str,
        replay: Sequence[str] = REPLAY,
        rerun: Sequence[Rerun] = (),
        dry: bool = False,
        must_pass: bool = False,
        port: int = 0,
    ) -> None:
        self.plan.write_text("\n".join(plan))
        files = (self.plan, self.calls, Path(self.head))
        attempt(
            self.out,
            replay,
            wait_until_quiet=self._wait,
            say=self.said.append,
            port=port,
            rerun=rerun,
            dry=dry,
            must_pass=must_pass,
            bench=[sys.executable, str(self.script), *map(str, files)],
        )

    @property
    def tries(self) -> int:
        return len(self.calls.read_text().splitlines())

    def kept(self, why: str) -> list[Path]:
        return sorted((self.out.parent / f".{why}").glob("c_r1.*"))

    @property
    def reported(self) -> bool:
        return bool(json.loads((self.out / "verdict.json").read_text())["ok"])


@pytest.fixture
def bench(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Bench:
    made = Bench(tmp_path)
    monkeypatch.setattr(provenance, "HERE", made.repo / "src")
    return made


@pytest.mark.parametrize("verdict", ["ok", UNREPORTED])
def test_a_finished_run_is_not_made_again(bench: Bench, verdict: str) -> None:
    bench.attempt(verdict)
    bench.attempt("ok")
    assert bench.tries == bench.waits == 1 and "done already" in bench.said[-1]


@pytest.mark.parametrize("why", [CRASHED, DISTURBED])
def test_a_run_that_says_nothing_of_the_system_is_made_again_and_kept_aside(
    bench: Bench, why: str
) -> None:
    bench.attempt(why, "ok")
    assert bench.tries == bench.waits == 2 and bench.reported  # quiet before each try
    [kept] = bench.kept("crashed" if why == CRASHED else "disturbed")
    assert json.loads((kept / "verdict.json").read_text())["problems"] == [why]
    assert (kept / "run.log").read_text().strip() == "the last line of its log"
    assert any(why in line for line in bench.said)


def test_a_run_that_never_succeeds_stops_the_experiment(bench: Bench) -> None:
    with pytest.raises(StopError, match="crashed at every one of 3 tries"):
        bench.attempt(CRASHED, CRASHED, CRASHED, "ok")
    assert bench.tries == 3 and len(bench.kept("crashed")) == 3
    bench.attempt("ok")  # started again, it is tried again
    assert bench.reported


def test_a_command_that_fails_before_any_run_stops_the_experiment_with_its_words(
    bench: Bench,
) -> None:
    with pytest.raises(StopError):
        bench.attempt(*["no such option"] * 3)
    assert any("no such option" in line for line in bench.said)


def test_an_unreported_run_is_made_again_only_if_asked(bench: Bench) -> None:
    bench.attempt(UNREPORTED)
    bench.attempt("ok", rerun=[Rerun.STALE])
    assert bench.tries == 1
    bench.attempt("ok", rerun=[Rerun.UNREPORTED])
    assert bench.tries == 2 and bench.reported and len(bench.kept("unreported")) == 1


def test_a_run_of_another_command_stops_the_experiment_unless_told_to_replace_it(
    bench: Bench,
) -> None:
    bench.attempt("ok", port=8000)
    bench.attempt("ok")  # the port says nothing about the run, nor does where it goes
    assert bench.tries == 1
    for other in (["results/traces/u.jsonl", *REPLAY[1:]], [*REPLAY, "--set", "order=fifo"]):
        with pytest.raises(StopError, match="another command"):
            bench.attempt("ok", replay=other)
    assert bench.tries == 1 and not bench.kept("stale")
    bench.attempt("ok", replay=other, rerun=[Rerun.STALE])
    assert bench.tries == 2 and len(bench.kept("stale")) == 1


def test_a_run_of_other_code_stops_the_experiment_and_docs_and_scripts_are_not_code(
    bench: Bench,
) -> None:
    bench.attempt("ok")
    bench.commit("docs/notes.md", "results\n")
    bench.commit("scripts/e9.sh", "# another experiment\n")
    bench.attempt("ok")
    assert bench.tries == 1
    bench.commit("src/a.py", "x = 2\n")
    with pytest.raises(StopError, match="other code"):
        bench.attempt("ok")
    bench.attempt("ok", rerun=[Rerun.STALE])
    assert bench.tries == 2
    # made with changes that were not committed: what it ran is not known
    config = json.loads((bench.out / "config.json").read_text())
    (bench.out / "config.json").write_text(json.dumps({**config, "dirty": True}))
    with pytest.raises(StopError, match="not committed"):
        bench.attempt("ok")


def test_no_run_starts_on_uncommitted_code(bench: Bench) -> None:
    (bench.repo / "notes.md").write_text("draft\n")
    bench.attempt("ok")  # docs do not hold a run back
    (bench.repo / "src" / "b.py").write_text("new = 1\n")
    bench.attempt("ok")  # nor does code one that is there already
    bench.out.rename(bench.out.with_name("other"))
    with pytest.raises(StopError, match="uncommitted changes"):
        bench.attempt("ok")
    assert bench.tries == 1


def test_code_edited_while_the_run_waits_stops_it_too(bench: Bench) -> None:
    bench.meanwhile = lambda: (bench.repo / "src" / "a.py").write_text("x = 3\n")
    with pytest.raises(StopError, match="uncommitted changes"):
        bench.attempt("ok")
    assert bench.waits == 1 and bench.tries == 0


@pytest.mark.parametrize("broken", ["", '{"ok": tr'])
def test_a_run_whose_files_were_cut_short_can_be_made_again(bench: Bench, broken: str) -> None:
    bench.attempt("ok")
    (bench.out / "config.json").write_text(broken)
    with pytest.raises(StopError, match="no record of"):
        bench.attempt("ok")
    bench.attempt("ok", rerun=[Rerun.STALE])
    assert bench.tries == 2
    (bench.out / "verdict.json").write_text(broken)  # it never ended
    bench.attempt("ok")
    assert bench.tries == 3 and len(bench.kept("crashed")) == 1


def test_two_experiments_take_turns(tmp_path: Path) -> None:
    said: list[str] = []
    order: list[str] = []
    waits = threading.Event()

    def say(text: str) -> None:
        said.append(text)
        waits.set()

    def second() -> None:
        with one_at_a_time(say, tmp_path / "lock"):
            order.append("second")

    other = threading.Thread(target=second)
    with one_at_a_time(said.append, tmp_path / "lock"):
        other.start()
        assert waits.wait(10)
        order.append("first")
    other.join(10)
    assert order == ["first", "second"] and said == ["waiting for another run to end"]


def test_a_run_left_half_done_is_moved_away(bench: Bench) -> None:
    bench.out.mkdir(parents=True)
    (bench.out / "events.jsonl").write_text("{}\n")  # no verdict: it never ended
    bench.attempt("ok")
    assert bench.tries == 1 and not (bench.out / "events.jsonl").exists()
    assert len(bench.kept("crashed")) == 1


def test_ctrl_c_ends_the_attempt_not_just_the_try(bench: Bench) -> None:
    with pytest.raises(KeyboardInterrupt):
        bench.attempt("Ctrl-C", "ok")
    assert bench.tries == 1


def test_a_dry_run_says_what_would_be_done_and_does_nothing(bench: Bench) -> None:
    bench.attempt(dry=True)
    assert bench.said[-1].endswith(" ".join(["replay", *REPLAY, "--out", str(bench.out)]))
    bench.attempt("ok")
    bench.attempt(dry=True)
    assert "done already" in bench.said[-1]
    bench.attempt(dry=True, replay=REPLAY[:1])
    assert "another command" in bench.said[-1]
    assert bench.tries == bench.waits == 1


def test_a_smoke_run_must_be_reported_and_fail_no_job(bench: Bench) -> None:
    with pytest.raises(StopError, match="did not pass"):
        bench.attempt(UNREPORTED, must_pass=True)
    with pytest.raises(StopError, match="did not pass"):  # nor the next time
        bench.attempt(must_pass=True)
    bench.attempt("ok", rerun=[Rerun.UNREPORTED])
    (bench.out / "events.jsonl").write_text("")
    bench.attempt(must_pass=True)
    failed = {"ev": "job_failed", "ts_ns": 0, "job": "j0"}
    (bench.out / "events.jsonl").write_text(json.dumps(failed) + "\n")
    with pytest.raises(StopError, match="did not pass"):
        bench.attempt(must_pass=True)

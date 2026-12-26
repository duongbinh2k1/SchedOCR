"""The experiment scripts: what each asks for, with nothing run."""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts"


def bash(script: str, **env: str) -> subprocess.CompletedProcess[str]:
    environ = {**os.environ, **env}
    return subprocess.run(["bash", "-c", script], capture_output=True, text=True, env=environ)


# in place of the environment's python: writes down each command of the bench
PYTHON = """#!/bin/bash
shift 2  # -m schedocr_bench.cli
echo "bench $*" >> "$CALLS"
[ "$1" != "${FAILS:-}" ]
"""


@pytest.fixture
def checkout(tmp_path: Path) -> Path:
    """A checkout with the scripts alone, its python and make replaced."""
    for path, text in (
        (".venv/bin/python", PYTHON),
        ("bin/make", '#!/bin/bash\necho "make $*" >> "$CALLS"\n'),
        *((f"scripts/{p.name}", p.read_text()) for p in SCRIPTS.glob("*.sh")),
    ):
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text(text)
        (tmp_path / path).chmod(0o755)
    (tmp_path / "results").mkdir()
    return tmp_path


def calls(checkout: Path, script: str, *args: str, **env: str) -> tuple[int, list[str]]:
    written = checkout / "calls"
    written.write_text("")
    path = f"{checkout / 'bin'}:{os.environ['PATH']}"
    done = bash(
        f'"{checkout}/scripts/{script}" {" ".join(args)}', CALLS=str(written), PATH=path, **env
    )
    return done.returncode, written.read_text().splitlines()


def runs(made: Sequence[str]) -> list[str]:
    return [
        c.split()[2].removeprefix("results/runs/") for c in made if c.startswith("bench attempt")
    ]


def test_e0_checks_the_budget_then_makes_its_two_runs(checkout: Path) -> None:
    status, made = calls(checkout, "e0.sh")
    assert status == 0 and made[0] == "make check-budget BUDGET_GIB=4"
    assert runs(made) == ["e0/smoke_4g_r1", "e0/capacity_mixed_4g_r1"]
    assert made[-1].startswith("bench report results/runs/e0/smoke_4g_r1 results/runs/e0/capa")


def test_e1_makes_every_system_at_every_budget(checkout: Path) -> None:
    status, made = calls(checkout, "e1.sh", "0.275", REPEATS="2")
    budgets = ("12", "8", "6", "4", "3", "2.5")
    assert status == 0
    assert runs(made) == [
        f"e1/{system}_{b}g_r{r}" for r in (1, 2) for b in budgets for system in ("B0", "B1", "P")
    ]
    assert (
        "bench trace results/traces/e1_mixed_l022.jsonl --mix mixed --pages-per-s 0.22 "
        "--seed 11 --jobs 20"
    ) in made
    assert (
        "bench attempt results/runs/e1/B0_2.5g_r2 -- results/traces/e1_mixed_l022.jsonl "
        "--policy B0 --budget-gib 2.5"
    ) in made


def test_e1_on_two_more_traces_runs_each_system_once_in_the_order_set(checkout: Path) -> None:
    status, made = calls(checkout, "e1_traces.sh", "0.275", REPEATS="3")
    assert status == 0 and runs(made) == [
        f"e1_traces/{name}_r1"
        for name in ("B1_8g_s14", "P_8g_s14", "B1_4g_s14", "P_4g_s14",
                     "P_8g_s15", "B1_8g_s15", "P_4g_s15", "B1_4g_s15")
    ]  # fmt: skip


def test_e2_reverts_one_mechanism_at_a_time(checkout: Path) -> None:
    status, made = calls(checkout, "e2.sh", "0.275", "4", "3", REPEATS="1")
    asked = {c.split()[2].split("/")[-1]: c.split("--budget-gib ")[1] for c in made if " -- " in c}
    assert status == 0 and asked == {
        f"{cell}_{b}g_r1": f"{b}{switch}"
        for b in (4, 3)
        for cell, switch in {
            "full": "",
            "no_edf": " --set order=fifo",
            "no_memory": " --set batch=fixed",
            "no_lookahead": " --set residency=lru",
            "no_recover": " --set oom=basic",
        }.items()
    }


def test_e3_makes_each_layout_three_times(checkout: Path) -> None:
    status, made = calls(checkout, "e3.sh", "0.275")
    layouts = ("1x8_shared", "2x4_shared", "2x4_fixed", "3x4_fixed")
    assert status == 0 and runs(made) == [f"e3/{x}_r{r}" for r in (1, 2, 3) for x in layouts]
    assert made[-2].endswith("--policy P --workers 3 --budget-gib 4 --set placement=fixed")


def test_a_run_or_trace_that_cannot_be_made_stops_the_script(checkout: Path) -> None:
    for step, last in (("attempt", "bench attempt"), ("trace", "bench trace")):
        status, made = calls(checkout, "e1.sh", "0.275", FAILS=step)
        assert status != 0 and made[-1].startswith(last)
        assert sum(c.startswith(last) for c in made) == 1


def test_a_dry_run_asks_the_bench_what_it_would_do_and_nothing_else(checkout: Path) -> None:
    status, made = calls(checkout, "e1.sh", "0.275", DRY="1")
    assert status == 0 and len(made) == len(runs(made)) == 18  # attempt reads DRY itself
    for off in ("", "0", "false"):
        status, made = calls(checkout, "e1.sh", "0.275", DRY=off)
        assert status == 0 and made[-1].startswith("bench report")
        assert "make check-budget BUDGET_GIB=4" in made


def test_a_script_runs_the_code_of_its_own_checkout(checkout: Path) -> None:
    # the environment may have been installed from another checkout (that of these tests)
    package = checkout / "src" / "schedocr_bench"
    package.mkdir(parents=True)
    (package / "__init__.py").touch()
    where = "import schedocr_bench; print(schedocr_bench.__file__)"
    done = bash(f'source "{checkout}/scripts/lib.sh"; "{sys.executable}" -c "{where}"')
    assert Path(done.stdout.strip()).is_relative_to(checkout)


def test_a_dataset_image_cannot_be_written_outside_its_folder(tmp_path: Path) -> None:
    spec = importlib.util.spec_from_file_location("fetch", ROOT / "scripts" / "fetch_dataset.py")
    assert spec is not None and spec.loader is not None
    fetch = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fetch)
    assert fetch.image_path(tmp_path, "a/b.jpg") == (tmp_path / "images" / "a" / "b.jpg").resolve()
    for name in ("../x.jpg", "/etc/x.jpg", "a/../../x.jpg", "", ".", "a/.."):
        with pytest.raises(ValueError, match="outside"):
            fetch.image_path(tmp_path, name)

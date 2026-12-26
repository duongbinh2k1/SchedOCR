"""``schedocr parse`` end to end on the fake runtime, and the options it refuses."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

import fakes
from helpers import profile
from schedocr.config.loader import save_profiles
from schedocr.core.kinds import TaskKind
from schedocr.core.profile import ProfileSet


def _parse(
    tmp_path: Path, files: list[Path], *extra: str, catalog_runtime: str = "fake"
) -> subprocess.CompletedProcess[str]:
    catalog = fakes.fake_catalog(tmp_path / "models.yaml", workflow="ppstructure-fake")
    catalog.write_text(catalog.read_text().replace("runtime: fake", f"runtime: {catalog_runtime}"))
    profiles = tmp_path / "profile.yaml"
    save_profiles(ProfileSet("fake", 50, [profile(k, "fake") for k in TaskKind]), profiles, "t")
    path = [str(Path(fakes.__file__).parent), *filter(None, [os.environ.get("PYTHONPATH")])]
    cmd = [
        sys.executable, "-m", "schedocr.cli", "parse", *map(str, files),
        "--out", str(tmp_path / "o"), "--catalog", str(catalog), "--profile", str(profiles),
        "--budget-gib", "1", "--assembly-processes", "1", "--runtime", "fake",
        "--plugin", "fakes", *extra,
    ]  # fmt: skip
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(path), "NO_COLOR": "1", "COLUMNS": "200"}
    return subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=120)


@pytest.fixture
def good(tmp_path: Path) -> Path:
    path = tmp_path / "good.png"
    rng = np.random.default_rng(0)
    cv2.imwrite(str(path), rng.integers(0, 255, (200, 300, 3), np.uint8))
    return path


def test_parse_writes_documents_and_exits_0(tmp_path: Path, good: Path) -> None:
    r = _parse(tmp_path, [good])
    assert r.returncode == 0, r.stderr
    assert "1 of 1 documents" in r.stdout
    assert list((tmp_path / "o" / "pages").rglob("*.md"))


def test_parse_says_which_document_failed_and_exits_1(tmp_path: Path, good: Path) -> None:
    bad = tmp_path / "bad.png"
    bad.write_bytes(good.read_bytes()[:200])  # the header is whole, the pixels are not
    r = _parse(tmp_path, [good, bad])
    assert r.returncode == 1
    assert "1-bad failed: " in r.stderr
    assert "1 of 2 documents" in r.stdout


def test_a_model_for_another_runtime_is_refused(tmp_path: Path, good: Path) -> None:
    r = _parse(tmp_path, [good], catalog_runtime="other")
    assert r.returncode != 0
    assert "needs runtime other, not fake" in r.stderr


def test_no_workers_is_refused(tmp_path: Path, good: Path) -> None:
    r = _parse(tmp_path, [good], "--workers", "0")
    assert r.returncode == 2
    assert "--workers" in r.stderr

"""Download OmniDocBench v1.6 at its pinned revision into data/omnidocbench/.

Usage: .venv/bin/python scripts/fetch_dataset.py [--root data/omnidocbench]

Writes OmniDocBench.json (the annotations) and images/<page> for every annotated page.
Files already there are kept; a download goes to <file>.part first.
"""

from __future__ import annotations

import argparse
import json
import urllib.parse
import urllib.request
from pathlib import Path

HF_REPO = "opendatalab/OmniDocBench"
HF_REVISION = "aa1ee96d106dbe53d0ae59474d75c6e6d9b53fec"  # v1.6, 1651 pages
BASE = f"https://huggingface.co/datasets/{HF_REPO}/resolve/{HF_REVISION}"


def fetch(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    with urllib.request.urlopen(url, timeout=120) as resp, part.open("wb") as f:
        while chunk := resp.read(1 << 20):
            f.write(chunk)
    part.rename(dest)


def image_path(root: Path, name: str) -> Path:
    """Where a page's image goes: under root/images/, whatever its annotated name says."""
    images = (root / "images").resolve()
    dest = (images / name).resolve()
    if dest == images or not dest.is_relative_to(images):
        raise ValueError(f"an image named {name!r} would go outside {images}")
    return dest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data/omnidocbench"))
    root = parser.parse_args().root
    annotations = root / "OmniDocBench.json"
    fetch(f"{BASE}/OmniDocBench.json", annotations)
    pages = json.loads(annotations.read_text(encoding="utf-8"))
    for i, page in enumerate(pages, 1):
        name = page["page_info"]["image_path"]
        fetch(f"{BASE}/images/{urllib.parse.quote(name)}", image_path(root, name))
        print(f"[{i}/{len(pages)}] {name}", flush=True)


if __name__ == "__main__":
    main()

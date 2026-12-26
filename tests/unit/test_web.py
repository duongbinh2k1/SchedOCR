"""The web interface's files."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

from schedocr.core.kinds import TaskKind
from schedocr.planner.policies import SWITCHES
from schedocr.server import app
from schedocr.server.assets import load_assets
from schedocr.server.intake import SUFFIXES
from schedocr.workflow.base import Role
from server_support import Server

WEB = Path(app.__file__).parent / "web"


def test_the_web_interface_is_served_with_everything_it_links_to(tmp_path: Path) -> None:
    http = Server(tmp_path).http
    index = http.get("/")
    assert index.status_code == 200 and index.headers["content-type"].startswith("text/html")
    for page in (index, http.get("/ui/index.html")):  # the same page, so the same policy
        policy = page.headers["content-security-policy"]
        assert "script-src 'self';" in policy and "frame-ancestors 'none'" in policy
    linked = set(re.findall(r'(?:src|href)="(/[^"]*)"', index.text))
    seen: set[str] = set()
    while linked - seen:
        path = (linked - seen).pop()
        seen.add(path)
        r = http.get(path)
        assert r.status_code == 200, path
        assert http.get(path, headers={"if-none-match": r.headers["etag"]}).status_code == 304
        if path.endswith(".js") and "vendor" not in path:
            assert r.headers["content-type"].startswith("text/javascript")
            linked |= {f"/ui/{name}" for name in re.findall(r'from "\./([^"]+)"', r.text)}
        if path.endswith(".css"):
            folder = path.rpartition("/")[0]
            linked |= {f"{folder}/{f}" for f in re.findall(r"url\(([^)]+\.woff2)\)", r.text)}
    assert {"/ui/render.js", "/ui/metrics.js"} <= seen
    assert sum("woff2" in p for p in seen) == 20 + 12  # KaTeX's, and the page's own
    # and nothing is there that it does not use
    files = {f"/ui/{path}" for path in load_assets()}
    assert {f for f in files - seen if not f.endswith("LICENSE")} == {"/ui/index.html"}
    for outside in ("/ui/../app.py", "/ui/%2e%2e/app.py", "/ui/none.js", "/ui/"):
        assert http.get(outside).status_code == 404, outside


def _in_node(tmp_path: Path, script: str) -> Any:
    """What ``script``, next to the page's own modules, prints as JSON."""
    for path in WEB.glob("*.js"):
        shutil.copy(path, tmp_path)
    (tmp_path / "package.json").write_text('{"type": "module"}')
    (tmp_path / "run.js").write_text(script)
    done = subprocess.run(
        ["node", str(tmp_path / "run.js")], capture_output=True, text=True, timeout=30
    )
    assert done.stdout, done.stderr
    return json.loads(done.stdout)


# The page asks every 10 ms; the server's answers, one after another: good, broken off, not JSON,
# none, an error of its own, one the page cannot take, good.
POLLING = """
import { Poller } from "./poll.js";
import { listJobs } from "./api.js";

globalThis.document = { hidden: false, addEventListener() {} };
const body = (json) => ({ ok: true, json });
const answers = [
  async () => body(async () => ({ jobs: 1 })),
  async () => body(async () => { throw new TypeError("terminated"); }),
  async () => body(async () => JSON.parse("<html>")),
  async () => { throw new TypeError("fetch failed"); },
  async () => ({ ok: false, status: 503, statusText: "", json: async () => ({ error: "x" }) }),
  async () => body(async () => ({ jobs: "a bug" })),
  async () => body(async () => ({ jobs: 2 })),
];
globalThis.fetch = () => answers.shift()();
process.on("unhandledRejection", (e) => said.push(e.message)); // to the console, in a browser
const said = [];
const poller = new Poller({
  ask: () => listJobs(1),
  take: ({ jobs }) => {
    if (jobs === "a bug") throw new Error(jobs);
    said.push(jobs);
    if (jobs === 2) { poller.stop(); console.log(JSON.stringify(said)); }
  },
  wait: () => 10,
  onAnswer: (answered) => said.push(answered),
});
poller.start();
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")
def test_the_page_goes_on_asking_whatever_the_server_answers(tmp_path: Path) -> None:
    assert _in_node(tmp_path, POLLING) == [
        True, 1, False, False, False, True, True, "a bug", True, 2
    ]  # fmt: skip


# A counter read every 2 s, from 4 at the start; then the page is hidden for 5 minutes, and two
# answers come close together.
RATES = """
import { parse, Recent } from "./metrics.js";
import { lately } from "./engine.js";

const recent = new Recent(180_000);
const said = [];
const read = (s, pages) => {
  recent.add(1000 * s, parse(`pages_total{worker="w0"} ${pages}\\npages_total{worker="w1"} 1`));
  const rate = recent.rate("pages_total", {}, 60_000);
  said.push(rate && [60 * rate.perSecond, lately(rate.seconds)]);
};
read(0, 4);
read(2, 5);
for (let s = 4; s < 120; s += 2) recent.add(1000 * s, parse(`pages_total ${s}`));
read(120, 179);
read(420, 200);
read(420.25, 201);
console.log(JSON.stringify([said, recent.values("pages_total").length, recent.values("none")]));
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")
def test_pages_per_minute_says_over_how_long(tmp_path: Path) -> None:
    said, kept, none = _in_node(tmp_path, RATES)
    assert said == [
        None,
        [30, "last 2 s"],
        [120, "last minute"],
        None,  # the answer before is too old to say anything about now
        [240, "last 1 s"],
    ]
    assert kept == 2 and none == []


def test_what_the_page_knows_by_name_is_the_server_s() -> None:
    def named(file: str, pattern: str) -> set[str]:
        return set(re.findall(pattern, (WEB / file).read_text()))

    [types] = named("library.js", r"const TYPES = \[(.*)\];")
    assert set(re.findall(r'"([^"]+)"', types)) == SUFFIXES
    assert named("engine.js", r'kind: "(\w+)"') == {str(kind) for kind in TaskKind}
    roles = {str(role) for role in Role}
    assert named("render.js", r'case "(\w+)":') <= roles
    assert named("style.css", r'\[data-role="(\w+)"\]') <= roles
    [policies] = named("engine.js", r"(?s)const POLICIES = \{(.*?)\n\};")
    switches = dict(re.findall(r'(\w+): \["[^"]*", \{(.*?)\}\]', policies, re.S))
    for switch, options in SWITCHES.items():
        assert set(re.findall(r"(\w+): \"", switches.pop(switch))) == set(options), switch
    assert not switches

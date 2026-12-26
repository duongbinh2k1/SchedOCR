"""The web interface's files."""

from __future__ import annotations

import re
from pathlib import Path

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

"""The pure packages must not import a runtime, ZeroMQ, the clock or I/O (docs/02 §2.7)."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[2] / "src" / "schedocr"
PURE = ["core", "planner", "workflow"]
FORBIDDEN = {
    "paddle", "paddlex", "paddleocr", "cv2", "zmq", "time", "datetime", "os", "io", "pathlib",
    "shutil", "tempfile", "socket", "subprocess", "threading", "multiprocessing",
    "importlib",  # a module named at run time escapes every rule here
    "random",  # randomness comes from a seeded generator passed in (06 §6.2)
}  # fmt: skip
# A workflow's assembly module runs in the assembly processes, never in the planner: it may
# use the pure-Python part of PaddleX (still not Paddle itself).
ASSEMBLY_MODULE = "assemble.py"
ASSEMBLY_ALLOWED = {"paddlex", "io"}  # io: BytesIO, to encode the figures it cuts
# A workflow's input module cuts model inputs in the worker processes: it may use OpenCV.
INPUTS_MODULE = "inputs.py"
INPUTS_ALLOWED = {"cv2"}
# allowed imports from inside the package, per pure package
ALLOWED_INTERNAL = {
    "core": {"core"},
    "planner": {"core", "planner", "workflow"},
    "workflow": {"core", "workflow"},
}


def _imports(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(), filename=str(path))
    names: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            # the package uses absolute imports only, so a relative one is reported as such
            module = node.module or ""
            if node.level:
                names.append("." * node.level + module)
            else:
                names.append(module)
                # ``from schedocr.workflow.ppstructure import inputs`` may import the module
                # schedocr.workflow.ppstructure.inputs: the names count as submodules too
                if module.split(".")[0] == "schedocr":
                    names += [f"{module}.{a.name}" for a in node.names]
        elif isinstance(node, ast.Call) and getattr(node.func, "id", None) == "open":
            names.append("open()")
    return names


@pytest.mark.parametrize("package", PURE)
def test_pure_packages_import_nothing_impure(package: str) -> None:
    bad = []
    for path in sorted((SRC / package).rglob("*.py")):
        for name in _imports(path):
            top = name.split(".")[0]
            exempt = (path.name == ASSEMBLY_MODULE and top in ASSEMBLY_ALLOWED) or (
                path.name == INPUTS_MODULE and top in INPUTS_ALLOWED
            )
            if top in FORBIDDEN and not exempt:
                bad.append(f"{path.relative_to(SRC)}: {name}")
            if package == "planner" and name.endswith((".assemble", ".inputs")):
                bad.append(f"{path.relative_to(SRC)}: {name} (for worker or assembly processes)")
            # the planner knows a workflow by its interface only, never a concrete one
            parts = name.split(".")
            concrete = parts[:2] == ["schedocr", "workflow"] and parts[2:3] not in ([], ["base"])
            if package == "planner" and concrete:
                bad.append(f"{path.relative_to(SRC)}: {name} (a concrete workflow)")
            if name == "open()":
                bad.append(f"{path.relative_to(SRC)}: open() (file I/O)")
            if top == "schedocr":
                sub = name.split(".")[1] if "." in name else ""
                if sub not in ALLOWED_INTERNAL[package]:
                    bad.append(f"{path.relative_to(SRC)}: {name}")
    assert not bad, "forbidden imports:\n" + "\n".join(bad)


def test_loading_the_builtin_plugins_imports_no_framework() -> None:
    import subprocess
    import sys

    code = (
        "import sys; from schedocr.plugins import load_builtin; load_builtin(); "
        "print(sorted(m for m in ('paddle', 'paddleocr', 'paddlex', 'cv2') if m in sys.modules))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"


def test_the_product_never_imports_the_bench() -> None:
    bad = [
        f"{path.relative_to(SRC)}: {name}"
        for path in sorted(SRC.rglob("*.py"))
        for name in _imports(path)
        if name.split(".")[0] == "schedocr_bench"
    ]
    assert not bad, "the product imports the bench:\n" + "\n".join(bad)


# Entry points and what they start: only these may import the node or the server.
ABOVE_NODE = {"node", "server", "cli.py"}


def test_nothing_below_the_node_imports_it() -> None:
    bad = []
    for path in sorted(SRC.rglob("*.py")):
        if path.relative_to(SRC).parts[0] in ABOVE_NODE:
            continue
        for name in _imports(path):
            if name.startswith(".") or name.split(".")[:2] in (
                ["schedocr", "node"],
                ["schedocr", "server"],
            ):
                bad.append(f"{path.relative_to(SRC)}: {name}")
    assert not bad, "imports from above:\n" + "\n".join(bad)


def test_the_node_never_imports_the_server() -> None:
    bad = [
        f"{path.relative_to(SRC)}: {name}"
        for path in sorted((SRC / "node").rglob("*.py"))
        for name in _imports(path)
        if name.split(".")[:2] == ["schedocr", "server"]
    ]
    assert not bad, "the node imports the server above it:\n" + "\n".join(bad)

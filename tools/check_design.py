"""Architecture checks for the isolated research engine. Semantic review remains mandatory."""

import ast
import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LAYERS = {
    "model": set(),
    "observation": {"model"},
    "inference": {"model"},
    "planner": {"inference", "model", "observation"},
    "emission": {"model"},
    "driver": {"model", "observation", "inference", "planner", "emission"},
}
FIELDS = {
    "question",
    "contract",
    "semantics",
    "observations",
    "reuse",
    "limits",
    "ablation",
    "transfer",
    "complexity",
    "decision",
}
PROBLEM = re.compile(
    r"(?i)(?<![a-z0-9])(?:(?:abc|arc|agc|awc)\d{2,4}[_ -]?[a-h]|(?:n?dp|tdpc)_[a-z])(?![a-z0-9])"
)


def inspect_source(text, layer, modules):
    tree = ast.parse(text)
    if PROBLEM.search(text):
        yield "problem identifier"
    for n in ast.walk(tree):
        if isinstance(n, (ast.ImportFrom, ast.Import)):
            names = [a.name for a in n.names] if isinstance(n, ast.Import) else [n.module or ""]
            for name in names:
                package = name.split(".")[0]
                if package in modules and modules[package] not in LAYERS[layer] | {layer}:
                    yield f"forbidden dependency {name}"
                if package in {
                    "core",
                    "cli",
                    "bench",
                    "backend",
                    "search",
                    "main",
                    "importlib",
                    "__import__",
                }:
                    yield f"forbidden dependency {name}"
                if (
                    package not in modules
                    and package not in sys.stdlib_module_names
                    and not (
                        layer in {"driver", "observation"}
                        and package
                        in {
                            "process",
                            "contract",
                            "project",
                            "dsl",
                            "provenance",
                            "recursive_ir",
                            "templates",
                        }
                    )
                ):
                    yield f"undeclared dependency {name}"
                if layer not in {"driver", "observation"} and package in {
                    "subprocess",
                    "os",
                    "socket",
                    "ctypes",
                    "multiprocessing",
                }:
                    yield f"execution outside runtime {name}"
        if isinstance(n, ast.Call):
            method = getattr(n.func, "attr", getattr(n.func, "id", None))
            if method in {"__import__", "eval", "exec"}:
                yield f"dynamic dependency {method}"
            if method in {"ask", "_evaluate", "_original", "_equivalent"} and layer != "observation":
                yield "direct oracle access"
            if method == "observe" and layer not in {"planner", "observation"}:
                yield "query outside planner"


def check(root=ROOT):
    rules = (root / "AGENTS.md").read_text()
    for i in range(1, 13):
        if f"R{i:02}" not in rules:
            yield f"missing rule {i}"
    if not (root / "DESIGN.md").is_file():
        yield "missing design"
    folder = root / "core"
    if not folder.exists():
        yield "missing experimental engine"
        return
    if not (folder / "design.toml").is_file():
        yield "missing design record"
        return
    data = tomllib.loads((folder / "design.toml").read_text())
    modules = data["layers"]
    if set(modules.values()) != set(LAYERS):
        yield "missing or unknown layer"
        return
    sources = list(folder.rglob("*.py"))
    if {p.stem for p in sources} != set(modules) or any(p.parent != folder for p in sources):
        yield "unregistered source"
        return
    covered = set()
    for record in data.get("mechanism", []):
        if any(not isinstance(record.get(k), str) or not record[k].strip() for k in FIELDS):
            yield "incomplete design record"
        if record.get("decision") not in {"experimental", "rejected", "adopted"}:
            yield "invalid decision"
        if record.get("decision") in {"adopted", "rejected"} and not record.get("review"):
            yield "decision missing review"
        covered.update(record.get("modules", []))
    if covered != set(modules):
        yield "design records do not cover modules"
    for p in sources:
        for reason in inspect_source(p.read_text(), modules[p.stem], modules):
            yield f"{p.name}: {reason}"


if __name__ == "__main__":
    issues = list(check())
    if issues:
        raise SystemExit("\n".join(issues))
    print("Design checks passed")

"""Check program directives and keep IR out of unit tests."""

from __future__ import annotations

import ast
import difflib
import re
import sys
import tokenize
import tomllib
from functools import cache
from io import StringIO
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXCLUDED = {"Inputs", "models", "installed"}
RUN = re.compile(r"^\s*# RUN:\s*(.*)$", re.MULTILINE)
GUIDANCE = (
    "Can a DSL program show this behavior? Write a program with RUN/CHECK. "
    "Otherwise, does the function have an independent definition to compare against? "
    "Write a unit test only then."
)

IR_BUILDERS = {
    "Call", "Evaluate", "For", "Function", "If", "LetStmt", "LoopRegion",
    "MeshRegion", "Module", "PrimFunction", "Return", "ShapeOf", "While",
    "TypeInferVisitor", "Yield", "infer_call", "make_call",
}
PROGRAM_LOADS = {"load_authored_ir", "load_namespace", "reload"}
IR_TEST_HELPERS = {
    "_assert_reshard_typeinfer_ok", "_evaluate_call", "cases", "check_case",
    "check_parser_case", "listed_identities",
}
IR_OPERATIONS = {
    "analysis": {"analyze", "build_scopes", "check_program", "covers_result", "footprint_of", "merged", "storage_bytes"},
    "cli": {"load_authored_ir", "load_namespace", "main"},
    "evaluator": {"evaluate"},
    "inspection": {"as_script", "hir_function_to_dot", "to_python"},
    "schedule": {"check_call", "finalize"},
    "tensor": {"eval_bitcast"},
    "transforms": {"transfer_meshes"},
    "typeinfer": {"derive_output_shard_layout", "inference_type"},
    "utils": {"check_multilinear_partials"},
    "verifier": {"verify_function", "verify_module", "verify_shape_of"},
}


def is_program(path: Path) -> bool:
    """Recognize a program by its location and filename, never by its directives."""
    try:
        relative = path.resolve().relative_to(ROOT / "tests")
    except ValueError:
        return False
    return (
        path.suffix == ".py"
        and not path.name.startswith(("_", "test_", "smoke_"))
        and path.name not in {"conftest.py", "common.py"}
        and not EXCLUDED.intersection(relative.parts)
    )


@cache
def program_names() -> frozenset[str]:
    """Names of programs and Python inputs shared by program tests."""
    return frozenset(
        path.name for path in (ROOT / "tests").rglob("*.py")
        if is_program(path) or ("Inputs" in path.parts and path.name != "__init__.py")
    )


def ir_lines(text: str) -> list[int]:
    """Find authored programs, program loads, or manually constructed IR in a unit test."""
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return []
    imports = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for name in node.names:
                if name.asname:
                    imports[name.asname] = name.name
        if isinstance(node, ast.ImportFrom) and node.module:
            for name in node.names:
                imports[name.asname or name.name] = f"{node.module}.{name.name}"
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if re.search(r"(?m)^\s*@(?:module|func|prim_func)\b", node.value):
                found.add(node.lineno)
            source = re.search(r"([\w.-]+\.py)(?::[\w.]*)?$", node.value)
            if source is not None and source[1] in program_names():
                found.add(node.lineno)
        if isinstance(node, ast.Call):
            if ir_call(node.func, imports):
                found.add(node.lineno)
        if isinstance(node, ast.ImportFrom) and node.module:
            if node.module.startswith(("tilefoundry.", "tilefoundry_nvidia.", "tilefoundry_apple.")) and ".models." in node.module:
                found.add(node.lineno)
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            for decorator in node.decorator_list:
                held = decorator.func if isinstance(decorator, ast.Call) else decorator
                name = held.attr if isinstance(held, ast.Attribute) else getattr(held, "id", "")
                if name in {"module", "func", "prim_func", "case"}:
                    found.add(decorator.lineno)
    return sorted(found)


def ir_call(function: ast.expr, imports: dict[str, str]) -> bool:
    """Recognize IR constructors, program operations, and the CLI test fixture."""
    if not isinstance(function, (ast.Name, ast.Attribute)):
        return False
    members = ast.unparse(function).split(".")
    qualified = [*imports.get(members[0], members[0]).split("."), *members[1:]]
    name = qualified[-1]
    if name in PROGRAM_LOADS or name in IR_TEST_HELPERS or name == "to_python":
        return True
    product = qualified[0] in {"tilefoundry", "tilefoundry_nvidia", "tilefoundry_apple"}
    if name in IR_BUILDERS and (product or qualified[0] != "ast"):
        return True
    if len(qualified) > 1 and qualified[-2] in IR_BUILDERS and name in {"from_parts", "new"}:
        return True
    if name == "tf" and len(qualified) == 1:
        return True
    if "models" in qualified and name == "build":
        return True
    if not product:
        return False
    if name in {"CudaEmitter", "eval_bitcast", "render_attr"}:
        return True
    return any(name in names and family in qualified[:-1] for family, names in IR_OPERATIONS.items())


def program_findings(text: str) -> list[tuple[int, str]]:
    """Validate RUN/CHECK spelling and require an observable check."""
    findings = []
    checks = False
    prefixes = {"CHECK"}
    for run in RUN.findall(text):
        for stated in re.findall(r"--check-prefix(?:es)?(?:=|\s+)([A-Za-z0-9_,-]+)", run):
            prefixes.update(stated.split(","))
    check = re.compile(r"(?:" + "|".join(map(re.escape, sorted(prefixes, key=len, reverse=True))) + r")(?:-(?:DAG|COUNT-[0-9]+|NOT|EMPTY|NEXT|SAME|LABEL))?(?:\{LITERAL\})?:")
    try:
        comments = [token for token in tokenize.generate_tokens(StringIO(text).readline) if token.type == tokenize.COMMENT]
    except (tokenize.TokenError, IndentationError):
        comments = []
    for token in comments:
        written = token.string.lstrip("# ")
        word = written.partition(":")[0].split("-", 1)[0]
        resembles = word in prefixes or word.startswith("CHECK") or difflib.SequenceMatcher(None, word, "CHECK").ratio() >= 0.75
        if resembles:
            if not check.match(written):
                findings.append((token.start[0], "unrecognized FileCheck directive"))
            else:
                checks = True
    runs = RUN.findall(text)
    if not runs:
        findings.append((1, "program has no RUN directive"))
    if not checks and not any(re.search(r"(?:^|\|)\s*(?:(?:build|canonical|diff|evaluate|execute|gradients|roundtrip|verify)\b|emit\b[^|]*\s--contracts\b)", run) for run in runs):
        findings.append((1, "RUN must check output with CHECK or a self-checking common function"))
    return findings


def findings(path: Path, text: str, legacy: set[str]) -> list[tuple[int, str]]:
    """Report directive errors or IR outside the remaining migration list."""
    if "Inputs" in path.parts:
        return []
    relative = path.resolve().relative_to(ROOT).as_posix()
    if is_program(path):
        return program_findings(text)
    if not path.name.startswith("test_") or path.suffix != ".py":
        return []
    lines = ir_lines(text)
    if relative in legacy:
        return [] if lines else [(1, "migration list entry no longer contains IR; remove it")]
    return [(line, GUIDANCE) for line in lines]


def main(arguments: list[str]) -> int:
    """Lint the supplied paths and reject stale migration entries."""
    rules = tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]["program_tests"]
    legacy = set(rules["legacy"])
    failed = False
    for name in arguments:
        path = Path(name)
        if not path.is_file() or not path.resolve().is_relative_to(ROOT / "tests"):
            continue
        for line, message in findings(path, path.read_text(), legacy):
            print(f"{path}:{line}: {message}")
            failed = True
    for name in sorted(legacy):
        path = ROOT / name
        if not path.is_file() or not ir_lines(path.read_text()):
            print(f"{name}:1: stale migration list entry; remove it")
            failed = True
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

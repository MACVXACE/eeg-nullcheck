"""No-synthetic-data gate (AST-based). Owner-maintained allowlist: tests/synthetic_allowlist.txt.

Inspects code, not text: comments and docstrings can never trip it.
Fails on:
  R1  any call to the legacy global RNG: np.random.<fn>(...) / numpy.random.<fn>(...)
      (only default_rng, Generator, PCG64, SeedSequence, BitGenerator are permitted)
  R2  any RNG *draw* method call (normal, uniform, randn, ...) in src/ or scripts/
      unless (path, enclosing qualname, method) is listed in the allowlist
  R3  any identifier (def/class/arg/variable/attribute/import alias) containing a banned stem
  R4  any import of unittest.mock / mock
  R5  any continuous-data processing call (.filter / .notch_filter / .resample / .apply_hilbert /
      filter_data) unless allowlisted -- NullCheck processes epoch-local samples only (SPEC §2.3)
"""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SCAN_DIRS = ("src", "scripts", "examples")
ALLOWLIST = REPO / "tests" / "synthetic_allowlist.txt"

DRAW_METHODS = {
    "normal", "standard_normal", "uniform", "random", "rand", "randn", "randint",
    "random_sample", "integers", "choice", "permutation", "permuted", "shuffle",
    "multivariate_normal", "laplace", "exponential", "poisson", "binomial",
}
SAFE_NP_RANDOM = {"default_rng", "Generator", "PCG64", "SeedSequence", "BitGenerator"}
BANNED_STEMS = ("synthetic", "simulat", "dummy", "fake", "mock")
BANNED_MODULES = ("unittest.mock", "mock")
CONTINUOUS_CALLS = {"filter", "notch_filter", "resample", "apply_hilbert", "filter_data"}


def _load_allowlist() -> set[tuple[str, str, str]]:
    entries: set[tuple[str, str, str]] = set()
    if not ALLOWLIST.exists():
        return entries
    for raw in ALLOWLIST.read_text().splitlines():
        line = raw.split("#", 1)[0].strip()
        if line:
            path, qualname, method = (p.strip() for p in line.split("::"))
            entries.add((path, qualname, method))
    return entries


def _dotted(node: ast.AST) -> str:
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
    return ".".join(reversed(parts))


class _Scanner(ast.NodeVisitor):
    def __init__(self, relpath: str, allow: set[tuple[str, str, str]]) -> None:
        self.relpath, self.allow = relpath, allow
        self.stack: list[str] = []
        self.violations: list[str] = []

    # --- scope tracking -------------------------------------------------
    def _scoped(self, node: ast.AST, name: str) -> None:
        self._check_ident(name, node)
        self.stack.append(name)
        self.generic_visit(node)
        self.stack.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        for a in node.args.args + node.args.kwonlyargs + node.args.posonlyargs:
            self._check_ident(a.arg, a)
        self._scoped(node, node.name)

    visit_AsyncFunctionDef = visit_FunctionDef  # type: ignore[assignment]

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._scoped(node, node.name)

    # --- identifiers ----------------------------------------------------
    def _check_ident(self, name: str, node: ast.AST) -> None:
        low = name.lower()
        for stem in BANNED_STEMS:
            if stem in low:
                self._fail(node, f"R3 banned identifier '{name}'")

    def visit_Name(self, node: ast.Name) -> None:
        if isinstance(node.ctx, ast.Store):
            self._check_ident(node.id, node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        self._check_ident(node.attr, node)
        self.generic_visit(node)

    def visit_Import(self, node: ast.Import) -> None:
        for a in node.names:
            if a.name in BANNED_MODULES:
                self._fail(node, f"R4 banned import '{a.name}'")
            self._check_ident(a.asname or a.name, node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        mod = node.module or ""
        if mod in BANNED_MODULES or any(a.name == "mock" for a in node.names):
            self._fail(node, f"R4 banned import from '{mod}'")
        for a in node.names:
            self._check_ident(a.asname or a.name, node)

    # --- calls ----------------------------------------------------------
    def visit_Call(self, node: ast.Call) -> None:
        dotted = _dotted(node.func)
        if dotted.startswith(("np.random.", "numpy.random.")):
            fn = dotted.rsplit(".", 1)[-1]
            if fn not in SAFE_NP_RANDOM:
                self._fail(node, f"R1 global RNG call '{dotted}'")
        elif isinstance(node.func, ast.Attribute) and node.func.attr in DRAW_METHODS:
            key = (self.relpath, ".".join(self.stack) or "<module>", node.func.attr)
            if key not in self.allow:
                self._fail(node, f"R2 RNG draw '{dotted}' not allowlisted as {'::'.join(key)}")
        name = node.func.attr if isinstance(node.func, ast.Attribute) else (
            node.func.id if isinstance(node.func, ast.Name) else "")
        if name in CONTINUOUS_CALLS:
            key = (self.relpath, ".".join(self.stack) or "<module>", name)
            if key not in self.allow:
                self._fail(node, f"R5 continuous-data call '{dotted or name}' not allowlisted as {'::'.join(key)}")
        self.generic_visit(node)

    def _fail(self, node: ast.AST, msg: str) -> None:
        self.violations.append(f"{self.relpath}:{getattr(node, 'lineno', '?')}: {msg}")


def scan(repo: Path = REPO) -> list[str]:
    allow = _load_allowlist()
    out: list[str] = []
    for d in SCAN_DIRS:
        if not (repo / d).exists():
            continue
        for py in sorted((repo / d).rglob("*.py")):
            rel = py.relative_to(repo).as_posix()
            s = _Scanner(rel, allow)
            s.visit(ast.parse(py.read_text(), filename=rel))
            out.extend(s.violations)
    return out


def test_no_synthetic_data_paths() -> None:
    violations = scan()
    if violations:
        pytest.fail("Synthetic-data gate failed:\n" + "\n".join(violations))

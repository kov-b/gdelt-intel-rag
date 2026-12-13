#!/usr/bin/env python3
"""Lint src/ for hard-coded calendar date literals (AGENTS.md §8 T1; allowlist: none)."""

from __future__ import annotations

import argparse
import ast
import re
import sys
from pathlib import Path

_ISO_DATE_RE = re.compile(r"\b(?:19|20)\d{2}-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12]\d|3[01])\b")


def _docstring_node_ids(tree: ast.AST) -> set[int]:
    ids: set[int] = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
            and node.body
        ):
            first = node.body[0]
            if (
                isinstance(first, ast.Expr)
                and isinstance(first.value, ast.Constant)
                and isinstance(first.value.value, str)
            ):
                ids.add(id(first.value))
    return ids


def lint_date_literals(root: Path) -> list[str]:
    """Scan all Python files under `src/` for hard-coded date literals (allowlist: none)."""
    src_dir = root / "src"
    if not src_dir.is_dir():
        return []

    violations: list[str] = []
    for py_file in sorted(src_dir.rglob("*.py")):
        rel = str(py_file.relative_to(root))
        text = py_file.read_text(encoding="utf-8")
        tree = ast.parse(text, filename=rel)
        doc_ids = _docstring_node_ids(tree)

        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and id(node) not in doc_ids
                and _ISO_DATE_RE.search(node.value)
            ):
                violations.append(
                    f"{rel}:{node.lineno}: hard-coded ISO date literal {node.value!r}"
                )
            elif isinstance(node, ast.Call):
                func_name = ""
                if isinstance(node.func, ast.Attribute):
                    func_name = node.func.attr
                elif isinstance(node.func, ast.Name):
                    func_name = node.func.id
                if (
                    func_name in {"date", "datetime"}
                    and node.args
                    and isinstance(node.args[0], ast.Constant)
                    and isinstance(node.args[0].value, int)
                    and not isinstance(node.args[0].value, bool)
                    and 1900 <= node.args[0].value <= 2100
                ):
                    yr = node.args[0].value
                    violations.append(
                        f"{rel}:{node.lineno}: hard-coded {func_name}({yr}, ...) literal"
                    )
    return violations


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Lint src/ for hard-coded date literals.")
    parser.add_argument("--root", type=Path, default=Path("."), help="Repository root path")
    parser.add_argument(
        "--warn-only",
        action="store_true",
        help="Report violations as warnings and exit 0 (non-blocking Z0 mode)",
    )
    args = parser.parse_args(argv)

    root = args.root.resolve()
    violations = lint_date_literals(root)
    if violations:
        prefix = "WARNING" if args.warn_only else "ERROR"
        for msg in violations:
            print(f"{prefix} [date_literal_lint]: {msg}", file=sys.stderr)
        return 0 if args.warn_only else 1

    print("date_literal_lint passed (0 violations).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

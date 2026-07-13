#!/usr/bin/env python3
"""Check that imports targeting this repository resolve to local modules."""

from __future__ import annotations

import ast
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PACKAGE_ROOTS = {
    path.name
    for path in ROOT.iterdir()
    if path.is_dir() and (path / "__init__.py").is_file()
}
MODULE_ROOTS = {path.stem for path in ROOT.glob("*.py")}
LOCAL_ROOTS = PACKAGE_ROOTS | MODULE_ROOTS


def module_exists(parts: list[str]) -> bool:
    if not parts:
        return True
    path = ROOT.joinpath(*parts)
    return path.with_suffix(".py").is_file() or (path / "__init__.py").is_file()


def relative_module(source: Path, level: int, module: str | None) -> list[str]:
    package = list(source.relative_to(ROOT).parent.parts)
    if level > 1:
        package = package[: -(level - 1)]
    if module:
        package.extend(module.split("."))
    return package


def main() -> int:
    failures: list[str] = []
    sources = sorted(
        path
        for path in ROOT.rglob("*.py")
        if not any(part.startswith(".") for part in path.relative_to(ROOT).parts)
    )

    for source in sources:
        tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
        for node in ast.walk(tree):
            candidates: list[list[str]] = []
            if isinstance(node, ast.Import):
                candidates.extend(alias.name.split(".") for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    base = relative_module(source, node.level, node.module)
                    if node.module:
                        candidates.append(base)
                    else:
                        candidates.extend(base + alias.name.split(".") for alias in node.names)
                elif node.module:
                    candidates.append(node.module.split("."))

            for parts in candidates:
                if parts and parts[0] in LOCAL_ROOTS and not module_exists(parts):
                    location = f"{source.relative_to(ROOT)}:{getattr(node, 'lineno', '?')}"
                    failures.append(f"{location}: unresolved local import {'.'.join(parts)}")

    if failures:
        print("\n".join(failures))
        return 1

    print(f"Checked {len(sources)} Python files: local imports resolve.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

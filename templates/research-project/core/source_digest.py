"""Content digests of project-local implementation source.

Benchmark identity must change when the evaluation code changes, even if a
human forgets to bump a version string. ``source_digest(builder)`` hashes the
builder's source file and every project-local module reachable through its
imports (relative imports and imports that resolve under the project root).

Only files under the project root (the directory containing ``core/``) are
included; third-party packages and DLEF adapters are external. The digest is
stable across checkouts because it hashes relative paths and file bytes.
"""

from __future__ import annotations

import ast
import hashlib
import inspect
from pathlib import Path
from typing import Any

from dlef.benchmark import canonical_digest

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _module_info(path: Path, root: Path) -> tuple[list[str], list[str]]:
    """Return (module_parts, package_parts) for a project-local source file."""

    try:
        relative = path.relative_to(root)
    except ValueError:
        return [], []
    if path.name == "__init__.py":
        module_parts = list(relative.parent.parts)
        return module_parts, list(module_parts)
    module_parts = list(relative.with_suffix("").parts)
    return module_parts, module_parts[:-1]


def _candidate_files(name_parts: list[str], root: Path) -> list[Path]:
    if not name_parts:
        return []
    leaf = root.joinpath(*name_parts)
    module = leaf.with_suffix(".py")
    if module.is_file():
        return [module]
    init = leaf / "__init__.py"
    if init.is_file():
        return [init]
    return []


def _imported_names(
    node: ast.Import | ast.ImportFrom, package_parts: list[str]
) -> list[list[str]]:
    names: list[list[str]] = []
    if isinstance(node, ast.Import):
        for alias in node.names:
            names.append(alias.name.split("."))
        return names
    if node.level:
        keep = len(package_parts) - (node.level - 1)
        if keep < 0:
            return names
        base = list(package_parts[:keep])
        if node.module:
            base.extend(node.module.split("."))
    elif node.module:
        base = node.module.split(".")
    else:
        base = []
    if not base:
        return names
    if node.module:
        names.append(base)
    for alias in node.names:
        if alias.name == "*":
            continue
        names.append(base + alias.name.split("."))
    return names


def source_digest(obj: Any) -> str:
    """Hash ``obj``'s source file and its project-local imports.

    Returns ``sha256:<hex>`` suitable for ``BenchmarkSpec.transform_digest``
    and ``BenchmarkSpec.metric_digests``. Fails loudly when the source file
    cannot be found or parsed: silently unpinned evaluator code is worse.
    """

    root = PROJECT_ROOT
    try:
        source = inspect.getsourcefile(obj) or inspect.getfile(obj)
    except TypeError as exc:
        raise ValueError(
            f"cannot locate source for {obj!r}; register a plain Python builder"
        ) from exc
    if not source:
        raise ValueError(f"cannot locate source for {obj!r}")
    start = Path(source).resolve()
    if not start.is_file():
        raise ValueError(f"source file not found for {obj!r}: {start}")

    visited: set[Path] = set()
    queue: list[Path] = [start]
    while queue:
        path = queue.pop()
        path = path.resolve()
        if path in visited:
            continue
        visited.add(path)
        try:
            text = path.read_text(encoding="utf-8")
        except OSError as exc:
            raise ValueError(f"cannot read source file {path}: {exc}") from exc
        try:
            tree = ast.parse(text, filename=str(path))
        except SyntaxError as exc:
            raise ValueError(f"cannot parse source file {path}: {exc}") from exc
        _, package_parts = _module_info(path, root)
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                for parts in _imported_names(node, package_parts):
                    for candidate in _candidate_files(parts, root):
                        if candidate.resolve() not in visited:
                            queue.append(candidate)

    payload: dict[str, str] = {}
    for path in sorted(visited):
        try:
            key = path.relative_to(root).as_posix()
        except ValueError:
            key = f"external/{path.name}"
        payload[key] = "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
    return canonical_digest(payload)

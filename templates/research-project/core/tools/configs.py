"""List / validate experiment configs.

This is a catalog, not a registry: it scans the documented config layout and
validates each file against the typed schema. It does not duplicate values.

Config directories carry the experiment's registry id as a zero-padded prefix
(``0002-ablation-lr/``) so the file tree follows the same order as
``input/experiments.yaml``. ``rename`` plans/applies that prefix for existing
directories.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.tools._bootstrap import ensure_core  # noqa: E402

ensure_core()

from dlef.config import load_config  # noqa: E402
from core.config import ProjectConfig  # noqa: E402
from core.experiments import (  # noqa: E402
    Experiment,
    ExperimentError,
    ExperimentRegistry,
)

EXPERIMENT_PREFIX = re.compile(r"^(\d{4})-(.+)$")


def _paths() -> list[Path]:
    paths: list[Path] = []
    base = ROOT / "input" / "configs" / "base.yaml"
    if base.is_file():
        paths.append(base)
    experiments = ROOT / "input" / "configs" / "experiments"
    if experiments.is_dir():
        paths.extend(sorted(experiments.rglob("*.yaml")))
    return paths


def _load(path: Path):
    return load_config(str(path), ProjectConfig)


def _parse_experiment_dir(name: str) -> tuple[str, int | None]:
    """``0002-ablation-lr`` -> ``("ablation-lr", 2)``; no prefix -> id None."""

    match = EXPERIMENT_PREFIX.match(name)
    if match:
        return match.group(2), int(match.group(1))
    return name, None


def _expected_experiment(path: Path) -> tuple[str, int | None]:
    relative = path.relative_to(ROOT / "input" / "configs")
    parts = relative.parts
    if len(parts) >= 3 and parts[0] == "experiments":
        return _parse_experiment_dir(parts[1])
    return "", None


def list_configs(check: bool) -> int:
    paths = _paths()
    if not paths:
        print("no configs found")
        return 0

    registry = ExperimentRegistry()
    try:
        entries = registry.load()
        registry_error = ""
    except ExperimentError as exc:
        entries = []
        registry_error = str(exc)

    rows = []
    failed = False
    for path in paths:
        relative = path.relative_to(ROOT)
        try:
            config = _load(path)
            schema = config.schema
            expected, prefix = _expected_experiment(path)
            if expected and schema.experiment != expected:
                raise ValueError(
                    f"experiment field {schema.experiment!r} does not match "
                    f"directory {expected!r}"
                )
            entry = next(
                (item for item in entries if item.name == schema.experiment), None
            )
            if check:
                if entry is None:
                    raise ValueError(
                        f"experiment {schema.experiment!r} has no id; register it with "
                        f"`python core/tools/experiments.py add {schema.experiment}`"
                    )
                if entry.status != "active":
                    raise ValueError(
                        f"experiment {schema.experiment!r} is {entry.status} "
                        f"(#{entry.id}); configs must use an active experiment"
                    )
                if expected and prefix is None:
                    raise ValueError(
                        f"config directory must carry the experiment id: "
                        f"rename it to {entry.directory_name()!r} "
                        f"(or run `python core/tools/configs.py rename --apply`)"
                    )
                if expected and prefix is not None and prefix != entry.id:
                    raise ValueError(
                        f"directory id {prefix:04d} != registry #{entry.id:04d} "
                        f"for experiment {schema.experiment!r}"
                    )
            rows.append(
                (
                    f"#{entry.id}" if entry else "-",
                    str(relative),
                    schema.experiment,
                    schema.data.name,
                    schema.data.version,
                    schema.model.name,
                    schema.loss.name,
                    schema.benchmark.name,
                )
            )
        except Exception as exc:  # noqa: BLE001 - show the bad config, keep scanning
            failed = True
            rows.append(("-", str(relative), "INVALID", str(exc), "", "", "", ""))

    if check and registry_error:
        failed = True
        print(f"registry: {registry_error}", file=sys.stderr)

    headers = (
        "id",
        "config",
        "experiment",
        "data",
        "version",
        "model",
        "loss",
        "benchmark",
    )
    print("| " + " | ".join(headers) + " |")
    print("|" + "|".join(["---"] * len(headers)) + "|")
    for row in rows:
        print("| " + " | ".join(row) + " |")
    if check and failed:
        return 1
    return 0


def rename_configs(apply: bool) -> int:
    """Prefix existing experiment directories with their registry id."""

    try:
        entries = ExperimentRegistry().load()
    except ExperimentError as exc:
        print(f"registry: {exc}", file=sys.stderr)
        return 2
    by_name = {entry.name: entry for entry in entries}
    root = ROOT / "input" / "configs" / "experiments"
    if not root.is_dir():
        print("(no experiment config directories)")
        return 0

    plans: list[tuple[Path, Path]] = []
    warnings: list[str] = []
    for path in sorted(root.iterdir()):
        if not path.is_dir():
            continue
        name, prefix = _parse_experiment_dir(path.name)
        entry: Experiment | None = by_name.get(name)
        if entry is None:
            warnings.append(f"skip {path.name}: experiment is not registered")
            continue
        target_name = entry.directory_name()
        if path.name == target_name:
            continue
        if prefix is not None and prefix != entry.id:
            warnings.append(
                f"skip {path.name}: prefix {prefix:04d} != registry #{entry.id:04d}"
            )
            continue
        target = path.with_name(target_name)
        if target.exists():
            warnings.append(f"skip {path.name}: target already exists ({target_name})")
            continue
        plans.append((path, target))

    for old, new in plans:
        print(f"{old.name} -> {new.name}")
    for warning in warnings:
        print(f"WARN: {warning}")
    if not plans:
        print("(no config directories need renumbering)")
        return 0
    if not apply:
        print()
        print("dry-run; pass --apply to rename")
        return 0

    print()
    print(
        "note: existing runs keep their original config_source path in the "
        "manifest; each run's config.resolved.json remains the snapshot."
    )
    for old, new in plans:
        old.rename(new)
    print(f"renamed {len(plans)} directory/ies")
    return 0


def show_config(path_text: str) -> int:
    path = Path(path_text)
    if not path.is_absolute():
        path = ROOT / path
    if not path.is_file():
        print(f"config not found: {path}", file=sys.stderr)
        return 2
    config = _load(path)
    print(f"config: {path}")
    print(f"digest: {config.digest}")
    print(config.dump())
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)

    list_parser = sub.add_parser("list", help="list and validate configs")
    list_parser.add_argument("--check", action="store_true")
    list_parser.set_defaults(func=lambda args: list_configs(args.check))

    rename_parser = sub.add_parser(
        "rename", help="prefix experiment config dirs with their registry id"
    )
    rename_parser.add_argument("--apply", action="store_true")
    rename_parser.set_defaults(func=lambda args: rename_configs(args.apply))

    show_parser = sub.add_parser("show", help="show a resolved config")
    show_parser.add_argument("config")
    show_parser.set_defaults(func=lambda args: show_config(args.config))

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())

"""Experiment ids: list, resolve, add, backfill.

Every experiment carries a short numeric id, so the owner can say
"experiment 3" and an agent can lock onto it without typing the full name.
Ids are allocated once (max + 1), never reused, never renumbered. The registry
is ``input/experiments.yaml``; runs also carry the id as an ``experiment_id``
manifest tag.

Views / commands:
  list        ids, names, status, run counts; flags unregistered run groups
  resolve     "3" / "#3" / full name -> full experiment name (agent lookup)
  add         register a new experiment and allocate the next id
  backfill    plan ids for experiments that already have runs but no entry
              (prints the plan; pass --apply to write it)

Examples:
  python core/tools/experiments.py
  python core/tools/experiments.py resolve 3
  python core/tools/experiments.py add v11-ranksim --note "RankSim + log target"
  python core/tools/experiments.py backfill --apply
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import date
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.tools._bootstrap import ensure_core  # noqa: E402

ensure_core()

from core.experiments import (  # noqa: E402
    DEFAULT_PATH,
    Experiment,
    ExperimentError,
    ExperimentRegistry,
)

_DEFAULT_OUTPUT = Path(os.environ.get("DLEF_OUTPUT_ROOT", str(ROOT / "output")))


def _run_index(runs_root: Path) -> tuple[dict[str, int], dict[str, str]]:
    """experiment -> run count, and experiment -> first started_at."""

    counts: dict[str, int] = {}
    first: dict[str, str] = {}
    if not runs_root.is_dir():
        return counts, first
    for path in runs_root.rglob("manifest.json"):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        experiment = str(payload.get("experiment", ""))
        if not experiment:
            continue
        counts[experiment] = counts.get(experiment, 0) + 1
        started = str(payload.get("started_at", ""))
        if experiment not in first or (started and started < first[experiment]):
            first[experiment] = started
    return counts, first


def _is_derived_eval(name: str, known: set[str]) -> bool:
    """``<experiment>-eval`` groups are covered by their parent's id."""

    return name.endswith("-eval") and name[: -len("-eval")] in known


def _cmd_list(args: argparse.Namespace, registry: ExperimentRegistry) -> int:
    entries = registry.load()
    counts, _ = _run_index(Path(args.runs))
    known = {entry.name for entry in entries}
    unregistered = sorted(
        name
        for name in counts
        if name not in known and not _is_derived_eval(name, known | set(counts))
    )

    if args.json:
        print(
            json.dumps(
                {
                    "registry": str(registry.path),
                    "experiments": [
                        {
                            **entry.to_dict(),
                            "runs": counts.get(entry.name, 0),
                        }
                        for entry in entries
                    ],
                    "unregistered": unregistered,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    print("| id | name | status | runs | note |")
    print("|---|---|---|---|---|")
    for entry in entries:
        print(
            f"| #{entry.id} | {entry.name} | {entry.status} | "
            f"{counts.get(entry.name, 0)} | {entry.note or '-'} |"
        )
    if unregistered:
        print()
        print("unregistered experiments with runs (no id yet):")
        for name in unregistered:
            print(f"  {name}  ({counts[name]} run(s))")
        print("  -> python core/tools/experiments.py backfill --apply")
    return 0


def _cmd_resolve(args: argparse.Namespace, registry: ExperimentRegistry) -> int:
    try:
        entry = registry.resolve(args.selector)
    except ExperimentError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(entry.name)
    return 0


def _cmd_add(args: argparse.Namespace, registry: ExperimentRegistry) -> int:
    try:
        entry = registry.add(args.name, note=args.note, status=args.status)
    except ExperimentError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"experiment added: #{entry.id} {entry.name}")
    print(f"registry: {registry.path}")
    return 0


def _cmd_backfill(args: argparse.Namespace, registry: ExperimentRegistry) -> int:
    entries = registry.load()
    counts, first = _run_index(Path(args.runs))
    known = {entry.name for entry in entries}
    missing = sorted(
        (
            name
            for name in counts
            if name not in known and not _is_derived_eval(name, known | set(counts))
        ),
        key=lambda name: (first.get(name, ""), name),
    )
    if not missing:
        print("(all run experiments are registered)")
        return 0

    next_id = registry.next_id()
    planned = [
        Experiment(
            id=next_id + offset,
            name=name,
            status="active",
            created=date.today().isoformat(),
            note=f"backfilled from {counts[name]} existing run(s)",
        )
        for offset, name in enumerate(missing)
    ]

    print("| id | experiment | runs | first run |")
    print("|---|---|---|---|")
    for entry in planned:
        print(
            f"| #{entry.id} | {entry.name} | {counts[entry.name]} | "
            f"{first.get(entry.name) or '-'} |"
        )
    if not args.apply:
        print()
        print("dry-run; pass --apply to write input/experiments.yaml")
        return 0

    registry.save([*entries, *planned])
    print()
    print(f"registered {len(planned)} experiment(s) in {registry.path}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--registry",
        default=str(DEFAULT_PATH),
        help="registry file (default input/experiments.yaml)",
    )
    parser.add_argument(
        "--runs",
        default=str(_DEFAULT_OUTPUT / "runs"),
        help="run store root (for run counts and backfill)",
    )
    sub = parser.add_subparsers(dest="command")

    list_parser = sub.add_parser("list", help="list experiments (default)")
    list_parser.add_argument("--json", action="store_true")
    list_parser.set_defaults(func=_cmd_list)

    resolve_parser = sub.add_parser("resolve", help="id/name -> full experiment name")
    resolve_parser.add_argument("selector", help="3, #3 or a full experiment name")
    resolve_parser.set_defaults(func=_cmd_resolve)

    add_parser = sub.add_parser("add", help="register an experiment (next id)")
    add_parser.add_argument("name")
    add_parser.add_argument("--note", default="")
    add_parser.add_argument("--status", choices=("active", "archived"), default="active")
    add_parser.set_defaults(func=_cmd_add)

    backfill_parser = sub.add_parser(
        "backfill", help="assign ids to experiments that already have runs"
    )
    backfill_parser.add_argument("--apply", action="store_true")
    backfill_parser.set_defaults(func=_cmd_backfill)

    args = parser.parse_args()
    registry = ExperimentRegistry(args.registry)
    try:
        if not getattr(args, "command", None):
            args.json = False
            return _cmd_list(args, registry)
        return args.func(args, registry)
    except ExperimentError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

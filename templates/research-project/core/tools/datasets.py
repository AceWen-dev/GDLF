"""Dataset and split versions: create, verify, list, diff, deprecate.

A dataset version is a directory under ``$DLEF_DATA_ROOT/curated/<name>/<version>/``
whose ``manifest.json`` lists every file (relative path, bytes, sha256). Its
card ``input/datasets/<name>/<version>.yaml`` pins ``manifest_sha256``;
``build_dataset`` verifies that hash on every load.

Split versions are immutable membership manifests under
``$DLEF_DATA_ROOT/splits/<name>/<version>/<split>/<split_id>.json`` where
``split_id = sha256(dataset, dataset_version, split, role memberships)``.
Configs select one with ``data.split_version``; loaders verify the id.

Commands:
  create     hash a curated directory, write manifest.json + dataset card
  verify     re-check card -> manifest -> every listed file
  list       list dataset cards (name, version, status, rows)
  diff       compare two dataset versions of one dataset
  deprecate  mark a dataset version deprecated (never delete)
  split      write a split version from a roles JSON mapping

Examples:
  python core/tools/datasets.py create --name frames --version 2026-12-30.1 \
    --rows 3206 --source "curated export"
  python core/tools/datasets.py list
  python core/tools/datasets.py verify --name frames --version 2026-12-30.1
  python core/tools/datasets.py diff --name frames 2026-12-30.1 2026-12-30.2
  python core/tools/datasets.py deprecate --name frames --version 2026-12-30.1
  python core/tools/datasets.py split --name frames --version 2026-12-30.1 \
    --split fivefold --roles-json roles.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import date
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.tools._bootstrap import ensure_core  # noqa: E402

ensure_core()

from core.data import cards as data_cards  # noqa: E402
from core.data.paths import curated_dir, data_root  # noqa: E402
from core.data.splits import write_split_version  # noqa: E402


def _input_dir() -> Path:
    return ROOT / "input"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_segment(value: str, label: str) -> str:
    text = str(value).strip()
    if not text or "/" in text or "\\" in text or text in {".", ".."}:
        raise ValueError(f"invalid {label}: {value!r}")
    return text


def _safe_relpath(value: str) -> bool:
    path = Path(value)
    return bool(value) and not path.is_absolute() and ".." not in path.parts


def _card_paths(name: str | None = None, version: str | None = None) -> list[Path]:
    root = _input_dir() / "datasets"
    if not root.is_dir():
        return []
    if name is not None and version is not None:
        path = data_cards.card_path(name, version, _input_dir())
        return [path] if path.is_file() else []
    paths = sorted(root.glob("*/*.yaml"))
    if name is not None:
        paths = [path for path in paths if path.parent.name == name]
    if version is not None:
        paths = [path for path in paths if path.stem == version]
    return paths


def _load_card(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(payload, dict):
        raise ValueError(f"dataset card is not a mapping: {path}")
    return payload


def _write_card(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(payload, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )


def _list_files(root: Path) -> list[dict[str, Any]]:
    files: list[dict[str, Any]] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if path.parent == root and path.name == "manifest.json":
            continue
        relative = path.relative_to(root).as_posix()
        files.append(
            {
                "path": relative,
                "bytes": path.stat().st_size,
                "sha256": _sha256(path),
            }
        )
    return files


def _load_manifest(name: str, version: str, card: dict[str, Any]) -> dict[str, Any] | None:
    rel = str(card.get("manifest", "") or "")
    if not rel:
        return None
    path = data_root() / rel
    if not path.is_file():
        raise FileNotFoundError(f"dataset manifest not found: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"dataset manifest is not a mapping: {path}")
    for key, expected in (("name", name), ("version", version)):
        if key in payload and str(payload[key]) != expected:
            raise ValueError(
                f"dataset manifest {path} declares {key}={payload[key]!r}, "
                f"expected {expected!r}"
            )
    return payload


def _parse_split_counts(text: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for item in text.split(","):
        item = item.strip()
        if not item:
            continue
        key, separator, raw = item.partition("=")
        if not separator or not key.strip():
            raise ValueError(f"invalid split count: {item!r} (expected name=count)")
        try:
            counts[key.strip()] = int(raw)
        except ValueError as exc:
            raise ValueError(f"invalid split count: {item!r}") from exc
    return counts


def cmd_create(args: argparse.Namespace) -> int:
    name = _safe_segment(args.name, "dataset name")
    version = _safe_segment(args.version, "dataset version")
    directory = curated_dir(name, version)
    if not directory.is_dir():
        raise ValueError(
            f"dataset directory not found: {directory} "
            "(place curated files under $DLEF_DATA_ROOT/curated/<name>/<version>/)"
        )
    manifest_path = directory / "manifest.json"
    if manifest_path.exists():
        raise ValueError(
            f"dataset version already has a manifest: {manifest_path}; "
            "versions are immutable — create a new version"
        )
    card_path = data_cards.card_path(name, version, _input_dir())
    if card_path.exists():
        raise ValueError(
            f"dataset card already exists: {card_path}; versions are immutable"
        )
    files = _list_files(directory)
    if not files:
        raise ValueError(f"dataset directory has no files: {directory}")

    created = args.created or date.today().isoformat()
    source = args.source or ""
    manifest: dict[str, Any] = {
        "name": name,
        "version": version,
        "files": files,
        "created": created,
        "provenance": {"source": source},
    }
    if args.rows is not None:
        manifest["rows"] = int(args.rows)
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    manifest_sha256 = _sha256(manifest_path)

    card: dict[str, Any] = {
        "name": name,
        "version": version,
        "manifest": f"curated/{name}/{version}/manifest.json",
        "manifest_sha256": manifest_sha256,
        "status": "active",
    }
    if args.rows is not None:
        card["rows"] = int(args.rows)
    if args.split_counts:
        card["splits"] = _parse_split_counts(args.split_counts)
    if args.sample_id:
        card["sample_id"] = args.sample_id
    if args.group_by:
        card["group_by"] = args.group_by
    if args.label_field:
        card["label"] = {
            "field": args.label_field,
            "unit": args.label_unit or "",
        }
    card["provenance"] = {"source": source, "created": created}
    _write_card(card_path, card)
    print(f"manifest: {manifest_path}")
    print(f"card: {card_path}")
    print(f"manifest_sha256: {manifest_sha256}")
    return 0


def cmd_list(args: argparse.Namespace) -> int:
    paths = _card_paths(args.name, args.version)
    if not paths:
        print("(no dataset cards)")
        return 0
    print("| dataset | version | status | rows | manifest_sha256 |")
    print("|---|---|---|---|---|")
    for path in paths:
        card = _load_card(path)
        short = str(card.get("manifest_sha256", "") or "-")[:12]
        print(
            f"| {card.get('name', path.parent.name)} | "
            f"{card.get('version', path.stem)} | "
            f"{card.get('status', 'active')} | "
            f"{card.get('rows', '-')} | {short} |"
        )
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    paths = _card_paths(args.name, args.version)
    if not paths:
        print("(no matching dataset cards)", file=sys.stderr)
        return 2
    failed = False
    for path in paths:
        card = _load_card(path)
        name = str(card.get("name", path.parent.name))
        version = str(card.get("version", path.stem))
        check = data_cards.check_dataset_card(name, version, _input_dir())
        if check.status != data_cards.OK:
            print(f"FAIL {name}@{version}: {check.message}")
            failed = True
            continue
        if not card.get("manifest"):
            print(f"OK   {name}@{version}: generated dataset (no manifest to verify)")
            continue
        manifest = _load_manifest(name, version, card)
        assert manifest is not None
        root = data_root() / "curated" / name / version
        listed: dict[str, dict[str, Any]] = {}
        problems: list[str] = []
        for entry in manifest.get("files", []):
            rel = str(entry.get("path", ""))
            if not _safe_relpath(rel):
                problems.append(f"unsafe path in manifest: {rel!r}")
                continue
            target = root / rel
            listed[rel] = entry
            if not target.is_file():
                problems.append(f"missing file: {rel}")
                continue
            if int(entry.get("bytes", target.stat().st_size)) != target.stat().st_size:
                problems.append(f"size changed: {rel}")
            elif str(entry.get("sha256", "")) != _sha256(target):
                problems.append(f"hash changed: {rel}")
        for actual in _list_files(root):
            if actual["path"] not in listed:
                problems.append(f"unlisted file: {actual['path']}")
        if problems:
            failed = True
            print(f"FAIL {name}@{version}:")
            for problem in problems:
                print(f"  - {problem}")
        else:
            print(f"OK   {name}@{version}: {len(listed)} file(s) verified")
    return 1 if failed else 0


def cmd_diff(args: argparse.Namespace) -> int:
    name = _safe_segment(args.name, "dataset name")
    old_version = _safe_segment(args.old, "old version")
    new_version = _safe_segment(args.new, "new version")
    old_card_path = data_cards.card_path(name, old_version, _input_dir())
    new_card_path = data_cards.card_path(name, new_version, _input_dir())
    for label, path in (("old", old_card_path), ("new", new_card_path)):
        if not path.is_file():
            raise FileNotFoundError(f"{label} dataset card not found: {path}")
    for version in (old_version, new_version):
        check = data_cards.check_dataset_card(name, version, _input_dir())
        if check.status != data_cards.OK:
            raise ValueError(f"cannot diff: {check.message}")
    old_card = _load_card(old_card_path)
    new_card = _load_card(new_card_path)
    old_manifest = _load_manifest(name, old_version, old_card) or {}
    new_manifest = _load_manifest(name, new_version, new_card) or {}

    lines: list[str] = []
    for field in ("rows", "status"):
        before, after = old_card.get(field), new_card.get(field)
        if before != after:
            lines.append(f"{field}: {before} -> {after}")
    old_splits = old_card.get("splits") or {}
    new_splits = new_card.get("splits") or {}
    for role in sorted(set(old_splits) | set(new_splits)):
        if old_splits.get(role) != new_splits.get(role):
            lines.append(
                f"splits.{role}: {old_splits.get(role, '-')} -> "
                f"{new_splits.get(role, '-')}"
            )
    old_source = (old_card.get("provenance") or {}).get("source")
    new_source = (new_card.get("provenance") or {}).get("source")
    if old_source != new_source:
        lines.append(f"provenance.source: {old_source!r} -> {new_source!r}")

    old_files = {entry["path"]: entry for entry in old_manifest.get("files", [])}
    new_files = {entry["path"]: entry for entry in new_manifest.get("files", [])}
    for rel in sorted(set(old_files) | set(new_files)):
        before, after = old_files.get(rel), new_files.get(rel)
        if before is None:
            lines.append(f"added file: {rel}")
        elif after is None:
            lines.append(f"removed file: {rel}")
        elif before.get("sha256") != after.get("sha256"):
            lines.append(f"changed file: {rel}")

    if not lines:
        print(f"no differences between {name}@{old_version} and {name}@{new_version}")
        return 0
    print(f"diff {name}@{old_version} -> {name}@{new_version}")
    for line in lines:
        print(f"  {line}")
    return 0


def cmd_deprecate(args: argparse.Namespace) -> int:
    name = _safe_segment(args.name, "dataset name")
    version = _safe_segment(args.version, "dataset version")
    path = data_cards.card_path(name, version, _input_dir())
    if not path.is_file():
        raise FileNotFoundError(f"dataset card not found: {path}")
    card = _load_card(path)
    if card.get("status") == "deprecated":
        print(f"already deprecated: {name}@{version}")
        return 0
    card["status"] = "deprecated"
    _write_card(path, card)
    print(f"deprecated: {name}@{version} ({path})")
    return 0


def cmd_split(args: argparse.Namespace) -> int:
    name = _safe_segment(args.name, "dataset name")
    version = _safe_segment(args.version, "dataset version")
    split = _safe_segment(args.split, "split name")
    roles_path = Path(args.roles_json)
    if not roles_path.is_file():
        raise FileNotFoundError(f"roles JSON not found: {roles_path}")
    roles = json.loads(roles_path.read_text(encoding="utf-8"))
    if not isinstance(roles, dict):
        raise ValueError(
            'roles JSON must be a mapping like {"train": [...], "val": [...], "test": [...]}'
        )
    check = data_cards.check_dataset_card(name, version, _input_dir())
    if check.status != data_cards.OK:
        raise ValueError(f"cannot attach split: {check.message}")
    path, payload = write_split_version(
        dataset=name,
        dataset_version=version,
        split=split,
        roles=roles,
        provenance={"source": args.source or f"datasets.py split ({roles_path.name})"},
    )
    print(f"split_id: {payload['split_id']}")
    print(f"path: {path}")
    counts = ", ".join(
        f"{role}={len(ids)}" for role, ids in sorted(payload["roles"].items())
    )
    print(f"roles: {counts}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    create = sub.add_parser("create", help="hash a curated dir; write manifest + card")
    create.add_argument("--name", required=True)
    create.add_argument("--version", required=True)
    create.add_argument("--rows", type=int, default=None)
    create.add_argument("--source", default="")
    create.add_argument("--created", default="")
    create.add_argument(
        "--split-counts",
        default="",
        help="optional card split counts, e.g. train=2044,val=205,test=746",
    )
    create.add_argument("--sample-id", default="")
    create.add_argument("--group-by", default="")
    create.add_argument("--label-field", default="")
    create.add_argument("--label-unit", default="")
    create.set_defaults(func=cmd_create)

    list_parser = sub.add_parser("list", help="list dataset cards")
    list_parser.add_argument("--name", default=None)
    list_parser.add_argument("--version", default=None)
    list_parser.set_defaults(func=cmd_list)

    verify = sub.add_parser("verify", help="verify card -> manifest -> files")
    verify.add_argument("--name", default=None)
    verify.add_argument("--version", default=None)
    verify.set_defaults(func=cmd_verify)

    diff = sub.add_parser("diff", help="compare two versions of a dataset")
    diff.add_argument("--name", required=True)
    diff.add_argument("old")
    diff.add_argument("new")
    diff.set_defaults(func=cmd_diff)

    deprecate = sub.add_parser("deprecate", help="mark a dataset version deprecated")
    deprecate.add_argument("--name", required=True)
    deprecate.add_argument("--version", required=True)
    deprecate.set_defaults(func=cmd_deprecate)

    split_parser = sub.add_parser("split", help="write a split version from roles JSON")
    split_parser.add_argument("--name", required=True)
    split_parser.add_argument("--version", required=True)
    split_parser.add_argument("--split", required=True)
    split_parser.add_argument("--roles-json", required=True)
    split_parser.add_argument("--source", default="")
    split_parser.set_defaults(func=cmd_split)

    args = parser.parse_args()
    try:
        return args.func(args)
    except (ValueError, KeyError, OSError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

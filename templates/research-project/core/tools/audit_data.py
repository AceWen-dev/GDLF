"""First-pass data audit for a DLEF project.

Checks what can be checked generically from the configured loaders:

- provenance cards: dataset card for the current recipe (and its manifest
  hash), weights card for ``model.init_checkpoint``, and cards for every
  version historical runs actually used;
- split sizes and DataSpec;
- numeric field statistics, NaNs/infs;
- duplicate sample ids within a split;
- sample-id overlap across splits;
- group overlap across splits (when PROJECT.yaml names a group key).

It is not a proof of no leakage. If your batches do not expose `sample_id` or
`group_by`, the audit reports a warning; add those keys to the dataset or audit
the membership manifest manually.

Read-only: it does not edit data, configs, runs, or manifests. Weights cards
are verified by hashing the referenced files, so large warm-start checkpoints
make this step IO-heavy.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.tools._bootstrap import ensure_core  # noqa: E402

ensure_core()

from dlef.benchmark import BenchmarkSpec  # noqa: E402
from dlef.config import ConfigError, load_config  # noqa: E402
from core.config import ProjectConfig  # noqa: E402
from core.data import cards as data_cards, make_loader  # noqa: E402
from core.data.build import transform_source_digest  # noqa: E402
from core.data.paths import data_root, split_version_path  # noqa: E402
from core.data.splits import load_split_manifest, load_split_version  # noqa: E402
from core.metrics.build import metric_source_digests  # noqa: E402

ROLES = ("train", "val", "test")


@dataclass
class Stat:
    n: int = 0
    total: float = 0.0
    total_sq: float = 0.0
    minimum: float = math.inf
    maximum: float = -math.inf
    bad: int = 0

    def add(self, value: Any) -> None:
        if torch.is_tensor(value):
            if not (value.is_floating_point() or value.dtype in {
                torch.uint8,
                torch.int8,
                torch.int16,
                torch.int32,
                torch.int64,
            }):
                return
            tensor = value.detach().to("cpu").float()
            finite = torch.isfinite(tensor)
            self.bad += int((~finite).sum().item())
            valid = tensor[finite]
            if valid.numel() == 0:
                return
            self.n += int(valid.numel())
            self.total += float(valid.sum().item())
            self.total_sq += float((valid * valid).sum().item())
            self.minimum = min(self.minimum, float(valid.min().item()))
            self.maximum = max(self.maximum, float(valid.max().item()))
            return
        if isinstance(value, bool):
            return
        if isinstance(value, (int, float)):
            number = float(value)
            if not math.isfinite(number):
                self.bad += 1
                return
            self.n += 1
            self.total += number
            self.total_sq += number * number
            self.minimum = min(self.minimum, number)
            self.maximum = max(self.maximum, number)
            return
        if isinstance(value, (list, tuple)):
            for item in value:
                self.add(item)

    def to_dict(self) -> dict[str, Any]:
        if self.n == 0:
            return {"n": 0, "bad": self.bad}
        mean = self.total / self.n
        variance = max(0.0, self.total_sq / self.n - mean * mean)
        return {
            "n": self.n,
            "mean": mean,
            "std": math.sqrt(variance),
            "min": self.minimum,
            "max": self.maximum,
            "bad": self.bad,
        }


def _batch_size(batch: Any) -> int:
    if not isinstance(batch, dict):
        return 0
    for value in batch.values():
        if torch.is_tensor(value) and value.ndim >= 1:
            return int(value.shape[0])
        if isinstance(value, (list, tuple)):
            return len(value)
    return 0


def _values(batch: Any, key: str) -> list[Any]:
    if not isinstance(batch, dict) or key not in batch:
        return []
    value = batch[key]
    if torch.is_tensor(value):
        if value.ndim == 0:
            return [value.item()]
        return value.detach().to("cpu").reshape(-1).tolist()
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def _is_placeholder(value: Any) -> bool:
    return not isinstance(value, str) or not value.strip() or (
        value.strip().startswith("<") and value.strip().endswith(">")
    )


def _audit_role(
    config: ProjectConfig,
    role: str,
    *,
    sample_key: str,
    label_key: str,
    group_key: str,
    limit: int,
) -> dict[str, Any]:
    loader = make_loader(config.data, role, config.seed)
    spec = loader.spec
    fields: dict[str, Stat] = defaultdict(Stat)
    ids: list[str] = []
    groups: list[str] = []
    batches = 0
    samples = 0

    for batch_index, batch in enumerate(loader):
        if limit and batch_index >= limit:
            break
        batches += 1
        samples += _batch_size(batch)
        for key, value in batch.items():
            fields[str(key)].add(value)
        for value in _values(batch, sample_key):
            ids.append(str(value))
        for value in _values(batch, group_key):
            groups.append(str(value))

    field_stats = {key: value.to_dict() for key, value in fields.items()}
    label_stats = field_stats.get(label_key)
    return {
        "batches": batches,
        "samples": samples,
        "spec": spec.to_dict() if spec is not None else None,
        "fields": field_stats,
        "labels": label_stats,
        "ids": ids,
        "groups": groups,
    }


def _input_dir(input_root: Path | None = None) -> Path:
    base = input_root if input_root is not None else ROOT
    return base / "input"


def _weights_cards(input_root: Path | None = None) -> dict[str, dict[str, Any]]:
    cards: dict[str, dict[str, Any]] = {}
    for path in sorted((_input_dir(input_root) / "weights").glob("*.yaml")):
        try:
            payload = yaml.safe_load(path.read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError):
            continue
        if isinstance(payload, dict) and payload.get("path"):
            cards[str(payload["path"])] = payload
    return cards


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _audit_cards(
    config: ProjectConfig,
    errors: list[str],
    warnings: list[str],
    input_root: Path | None = None,
) -> None:
    """Provenance cards for the current recipe: dataset + warm-start weights."""

    check = data_cards.check_dataset_card(
        config.data.name, config.data.version, _input_dir(input_root)
    )
    if check.status == data_cards.NO_DATA_ROOT:
        warnings.append(check.message)
    elif check.status != data_cards.OK:
        errors.append(check.message)
    elif str(check.card.get("status", "active")) == "deprecated":
        warnings.append(
            f"dataset {config.data.name}@{config.data.version} is deprecated; "
            "use an active version for new runs"
        )

    if str(getattr(config.data, "split_version", "") or ""):
        try:
            load_split_version(config.data)
        except RuntimeError:
            warnings.append(
                "DLEF_DATA_ROOT not set; skipped split version manifest check"
            )
        except (OSError, ValueError) as exc:
            errors.append(f"split version check failed: {exc}")

    init = str(getattr(config.model, "init_checkpoint", "") or "")
    if not init:
        return
    try:
        target = data_root() / init
    except RuntimeError:
        warnings.append("DLEF_DATA_ROOT not set; skipped weights card check")
        return
    if not target.is_file():
        errors.append(f"model.init_checkpoint not found under $DLEF_DATA_ROOT: {init}")
        return
    card = _weights_cards(input_root).get(init)
    if card is None:
        errors.append(
            f"weights card missing for model.init_checkpoint {init}: "
            "add input/weights/<name>.yaml with its sha256"
        )
    elif str(card.get("sha256", "")) != _sha256(target):
        errors.append(f"weights card hash mismatch: {init} changed since the card was written")


def _audit_benchmark_sources(
    config: ProjectConfig,
    brief: dict[str, Any],
    errors: list[str],
    warnings: list[str],
    input_root: Path | None = None,
) -> None:
    """The frozen benchmark must match the current evaluator source hashes."""

    benchmark = brief.get("benchmark", {}) if isinstance(brief, dict) else {}
    if not isinstance(benchmark, dict):
        return
    name = str(benchmark.get("name", "") or "")
    if _is_placeholder(name):
        return
    path = _input_dir(input_root) / "benchmarks" / f"{name}.json"
    if not path.is_file():
        warnings.append(f"benchmark manifest not found: {path}; skipped source check")
        return
    try:
        spec = BenchmarkSpec.load(path)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        errors.append(f"benchmark: cannot load {path}: {exc}")
        return
    if not spec.transform_digest or not spec.metric_digests:
        errors.append(
            f"benchmark {spec.name!r} has no source digests; re-freeze it with "
            "core/tools/benchmark.py create (new benchmark file)"
        )
        return
    try:
        current_transform = transform_source_digest(config.data.eval_transform)
        current_metrics = metric_source_digests(config.metrics)
    except ValueError as exc:
        errors.append(f"benchmark source digest failed: {exc}")
        return
    if spec.transform_digest != current_transform:
        errors.append(
            f"benchmark eval transform source changed for {spec.name!r} "
            f"({spec.transform_digest[:19]}... -> {current_transform[:19]}...); "
            "create a new benchmark manifest"
        )
    if dict(spec.metric_digests) != current_metrics:
        changed = sorted(
            name
            for name in set(spec.metric_digests) | set(current_metrics)
            if spec.metric_digests.get(name) != current_metrics.get(name)
        )
        errors.append(
            f"benchmark metric source changed for {changed}; "
            "create a new benchmark manifest"
        )


def _audit_run_data_versions(
    runs_root: Path,
    errors: list[str],
    warnings: list[str],
    input_root: Path | None = None,
) -> None:
    """Historical runs must stay explainable: cards exist and bytes still match."""

    if not runs_root.is_dir():
        return
    counts: Counter[str] = Counter()
    for manifest_path in runs_root.rglob("manifest.json"):
        try:
            payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        for version in (payload.get("data_versions") or {}).values():
            text = str(version)
            if "@" in text:
                counts[text] += 1

    input_dir = _input_dir(input_root)
    missing: Counter[str] = Counter()
    no_root = False
    for version, count in sorted(counts.items()):
        name, _, ver = version.partition("@")
        check = data_cards.check_dataset_card(name, ver, input_dir)
        if check.status == data_cards.MISSING_CARD:
            missing[version] = count
        elif check.status == data_cards.NO_DATA_ROOT:
            no_root = True
        elif check.status != data_cards.OK:
            errors.append(f"{check.message} (used by {count} run(s))")
    for version, count in sorted(missing.items()):
        warnings.append(f"{count} run(s) use {version} without a dataset card")
    if no_root:
        warnings.append(
            "DLEF_DATA_ROOT not set; skipped historical dataset manifest hash checks"
        )


def _audit_run_split_versions(
    runs_root: Path,
    errors: list[str],
    warnings: list[str],
) -> None:
    """Historical runs that pinned a split_version must still resolve to it."""

    if not runs_root.is_dir():
        return
    refs: Counter[tuple[str, str, str, str]] = Counter()
    for spec_path in runs_root.rglob("data_spec.json"):
        try:
            payload = json.loads(spec_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(payload, dict):
            continue
        for spec in payload.values():
            if not isinstance(spec, dict):
                continue
            provenance = spec.get("provenance")
            if not isinstance(provenance, dict):
                continue
            split_id = str(provenance.get("split_id", "") or "")
            if not split_id:
                continue
            dataset = str(spec.get("name", "") or "")
            version_text = str(spec.get("version", "") or "")
            if "@" in version_text:
                name, _, version = version_text.partition("@")
                dataset = dataset or name
            else:
                version = version_text
            recipe = provenance.get("recipe")
            split = str(provenance.get("split", "") or "") or (
                str(recipe.get("split", "") or "")
                if isinstance(recipe, dict)
                else ""
            )
            if not dataset or not version or not split:
                continue
            refs[(dataset, version, split, split_id)] += 1
    if not refs:
        return
    try:
        data_root()
    except RuntimeError:
        warnings.append(
            "DLEF_DATA_ROOT not set; skipped historical split manifest checks"
        )
        return
    for (dataset, version, split, split_id), count in sorted(refs.items()):
        path = split_version_path(dataset, version, split, split_id)
        if not path.is_file():
            errors.append(
                f"split manifest missing for {dataset}@{version}/{split} "
                f"{split_id} (used by {count} run(s))"
            )
            continue
        try:
            payload = load_split_manifest(path)
        except ValueError as exc:
            errors.append(f"{exc} (used by {count} run(s))")
            continue
        if str(payload.get("split_id", "")) != split_id:
            errors.append(
                f"split manifest {path} has id {payload.get('split_id')!r}, "
                f"expected {split_id} (used by {count} run(s))"
            )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", default=str(ROOT / "input" / "configs" / "base.yaml")
    )
    parser.add_argument("--project", default=str(ROOT / "PROJECT.yaml"))
    parser.add_argument(
        "--limit",
        type=int,
        default=20,
        help="max batches per split; 0 = all (default: 20)",
    )
    parser.add_argument(
        "--runs",
        default=str(ROOT / "output" / "runs"),
        help="run store root for the historical dataset-card check",
    )
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    if args.limit < 0:
        parser.error("--limit must be >= 0")

    errors: list[str] = []
    warnings: list[str] = []
    brief: dict[str, Any] = {}
    project_path = Path(args.project)
    if project_path.is_file():
        try:
            payload = yaml.safe_load(project_path.read_text(encoding="utf-8"))
            brief = payload if isinstance(payload, dict) else {}
        except (OSError, yaml.YAMLError) as exc:
            warnings.append(f"cannot read PROJECT.yaml: {exc}")

    data = brief.get("data", {}) if isinstance(brief, dict) else {}
    splits = brief.get("splits", {}) if isinstance(brief, dict) else {}
    sample_key = str(data.get("sample_id", "sample_id"))
    label_key = str(data.get("labels", "label"))
    group_key = str(splits.get("group_by", "group"))
    check_groups = group_key.strip().lower() not in {"none", "n/a", "na"}
    for key in (sample_key, label_key, group_key):
        if _is_placeholder(key):
            warnings.append(f"PROJECT.yaml key {key!r} is a placeholder")

    try:
        config = load_config(args.config, ProjectConfig).schema
    except (OSError, ConfigError, ValueError) as exc:
        print(f"ERROR: cannot load config {args.config}: {exc}", file=sys.stderr)
        return 1

    # Provenance cards first: cheap checks that fail fast before any data
    # iteration, so a missing card is never buried under batch statistics.
    _audit_cards(config, errors, warnings)
    _audit_benchmark_sources(config, brief, errors, warnings)
    _audit_run_data_versions(Path(args.runs), errors, warnings)
    _audit_run_split_versions(Path(args.runs), errors, warnings)

    results: dict[str, Any] = {}
    try:
        for role in ROLES:
            results[role] = _audit_role(
                config,
                role,
                sample_key=sample_key,
                label_key=label_key,
                group_key=group_key if check_groups else "",
                limit=args.limit,
            )
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"ERROR: audit failed: {exc}", file=sys.stderr)
        return 1

    id_sets = {
        role: set(result["ids"]) for role, result in results.items() if result["ids"]
    }
    group_sets = (
        {
            role: set(result["groups"])
            for role, result in results.items()
            if result["groups"]
        }
        if check_groups
        else {}
    )
    overlaps: dict[str, int] = {}
    for left in ROLES:
        for right in ROLES:
            if left >= right:
                continue
            if left in id_sets and right in id_sets:
                overlaps[f"ids:{left}/{right}"] = len(
                    id_sets[left] & id_sets[right]
                )
            if left in group_sets and right in group_sets:
                overlaps[f"groups:{left}/{right}"] = len(
                    group_sets[left] & group_sets[right]
                )

    for role, result in results.items():
        if not result["ids"]:
            warnings.append(f"{role}: sample_id {sample_key!r} not found")
        else:
            duplicates = len(result["ids"]) - len(set(result["ids"]))
            if duplicates:
                errors.append(f"{role}: {duplicates} duplicate sample ids")
        if check_groups and not result["groups"]:
            warnings.append(f"{role}: group key {group_key!r} not found")
        for field, stats in result["fields"].items():
            if stats.get("bad", 0):
                errors.append(f"{role}.{field}: {stats['bad']} NaN/inf values")
    if _is_placeholder(label_key) or all(
        result["labels"] is None for result in results.values()
    ):
        warnings.append(f"labels key {label_key!r} not found")
    for name, count in overlaps.items():
        if count:
            errors.append(f"split overlap {name}: {count} shared values")

    if args.json:
        print(
            json.dumps(
                {
                    "ok": not errors,
                    "config": args.config,
                    "keys": {
                        "sample_id": sample_key,
                        "labels": label_key,
                        "group_by": group_key,
                    },
                    "splits": {
                        role: {
                            key: value
                            for key, value in result.items()
                            if key not in {"ids", "groups"}
                        }
                        for role, result in results.items()
                    },
                    "overlaps": overlaps,
                    "errors": errors,
                    "warnings": warnings,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0 if not errors else 1

    print(f"DATA AUDIT {args.config}")
    print(f"data: {config.data.name}@{config.data.version}")
    for role, result in results.items():
        print(
            f"[{role}] batches={result['batches']} samples={result['samples']} "
            f"ids={len(set(result['ids']))} groups={len(set(result['groups']))}"
        )
        for field, stats in result["fields"].items():
            if stats.get("n", 0) == 0:
                print(f"  {field}: no numeric values")
                continue
            print(
                f"  {field}: n={stats['n']} mean={stats['mean']:.6g} "
                f"std={stats['std']:.6g} min={stats['min']:.6g} "
                f"max={stats['max']:.6g} bad={stats['bad']}"
            )
    if overlaps:
        print("overlaps:")
        for name, count in sorted(overlaps.items()):
            print(f"  {name}: {count}")
    for warning in warnings:
        print(f"WARN: {warning}")
    for error in errors:
        print(f"ERROR: {error}")
    print(f"RESULT: {'OK' if not errors else 'FAIL'} ({len(errors)} errors)")
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())

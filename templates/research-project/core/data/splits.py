"""Materialized split strategies.

A split is an explicit mapping ``role -> list[int]``. It is created once and
recorded in ``DataSpec.splits``; loaders never call ``random_split`` at runtime.

The synthetic placeholder generates each role from its own data seed, so the
test membership does not drift when ``n_train`` changes or when a run uses a
different training seed. A real project should load a materialized membership
manifest from ``$DLEF_DATA_ROOT`` instead.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from dlef.benchmark import canonical_digest

from .paths import split_version_path

SplitIndices = dict[str, list[int]]

ROLE_SEED_OFFSET = {"train": 0, "val": 1, "test": 2}


def holdout(n_train: int, n_val: int, n_test: int, seed: int) -> SplitIndices:
    return {
        "train": list(range(n_train)),
        "val": list(range(n_val)),
        "test": list(range(n_test)),
    }


SPLITTERS: dict[str, Callable[[int, int, int, int], SplitIndices]] = {
    "holdout": holdout,
}


def make_split(
    name: str,
    n_train: int,
    n_val: int,
    n_test: int,
    seed: int,
) -> SplitIndices:
    try:
        splitter = SPLITTERS[name]
    except KeyError as exc:
        raise ValueError(
            f"unknown data.split: {name!r}; available: {sorted(SPLITTERS)}"
        ) from exc
    return splitter(n_train, n_val, n_test, seed)


def role_seed(seed: int, role: str) -> int:
    try:
        return seed + ROLE_SEED_OFFSET[role]
    except KeyError as exc:
        raise ValueError(
            f"unknown data role: {role!r}; available: {sorted(ROLE_SEED_OFFSET)}"
        ) from exc


def membership_ids(
    split_name: str,
    indices: SplitIndices,
    seed: int,
    dataset_version: str,
) -> dict[str, str]:
    ids: dict[str, str] = {}
    for role, role_indices in indices.items():
        payload = {
            "split": split_name,
            "seed": seed,
            "dataset_version": dataset_version,
            "role": role,
            "indices": role_indices,
        }
        data = json.dumps(
            payload, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        digest = hashlib.sha256(data).hexdigest()[:16]
        ids[role] = f"{split_name}@{digest}/{role}"
    return ids


# ---------------------------------------------------------------------------
# Materialized split versions
# ---------------------------------------------------------------------------


def _sorted_ids(ids: Sequence[Any]) -> list[Any]:
    return sorted(ids, key=lambda value: json.dumps(value, sort_keys=True))


def split_digest(
    dataset: str,
    dataset_version: str,
    split: str,
    roles: Mapping[str, Sequence[Any]],
) -> str:
    """Content id of a split version: dataset + version + split + role memberships."""

    payload = {
        "dataset": dataset,
        "dataset_version": dataset_version,
        "split": split,
        "roles": {role: _sorted_ids(list(ids)) for role, ids in sorted(roles.items())},
    }
    return canonical_digest(payload)


def membership_ids_from_roles(
    dataset: str,
    dataset_version: str,
    split: str,
    roles: Mapping[str, Sequence[Any]],
) -> dict[str, str]:
    """Per-role membership ids (role-only dependency keeps test id stable)."""

    ids: dict[str, str] = {}
    for role, role_ids in sorted(roles.items()):
        payload = {
            "dataset": dataset,
            "dataset_version": dataset_version,
            "split": split,
            "role": role,
            "ids": _sorted_ids(list(role_ids)),
        }
        digest = canonical_digest(payload).split(":", 1)[-1][:16]
        ids[role] = f"{split}@{digest}/{role}"
    return ids


def _validate_roles(roles: Any) -> dict[str, list[Any]]:
    """Validate role membership: non-empty, no duplicate/overlapping ids."""

    if not isinstance(roles, Mapping) or not roles:
        raise ValueError("roles must be a non-empty mapping of role -> id list")
    cleaned: dict[str, list[Any]] = {}
    seen: dict[str, str] = {}
    for role, role_ids in roles.items():
        role_name = str(role).strip()
        if not role_name:
            raise ValueError("role names must not be empty")
        if isinstance(role_ids, (str, bytes)) or not isinstance(role_ids, Sequence):
            raise ValueError(f"role {role_name!r} must be a list of sample ids")
        ids = list(role_ids)
        if not ids:
            raise ValueError(f"role {role_name!r} is empty")
        if len({json.dumps(item, sort_keys=True) for item in ids}) != len(ids):
            raise ValueError(f"role {role_name!r} contains duplicate sample ids")
        for item in ids:
            key = json.dumps(item, sort_keys=True)
            if key in seen and seen[key] != role_name:
                raise ValueError(
                    f"split roles overlap: sample id {item!r} is in both "
                    f"{seen[key]!r} and {role_name!r}"
                )
            seen[key] = role_name
        cleaned[role_name] = ids
    return cleaned


def write_split_version(
    *,
    dataset: str,
    dataset_version: str,
    split: str,
    roles: Mapping[str, Sequence[Any]],
    provenance: Mapping[str, Any] | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Write (or return the existing) immutable split manifest for ``roles``.

    Roles must be non-empty, each a list of sample ids, with no duplicates
    within a role and no overlap between roles.
    """

    cleaned = _validate_roles(roles)
    split_id = split_digest(dataset, dataset_version, split, cleaned)
    path = split_version_path(dataset, dataset_version, split, split_id)
    if path.is_file():
        payload = load_split_manifest(path)
        return path, payload
    payload = {
        "dataset": dataset,
        "dataset_version": dataset_version,
        "split": split,
        "split_id": split_id,
        "roles": cleaned,
        "provenance": dict(provenance or {}),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return path, payload


def load_split_manifest(path: str | Path) -> dict[str, Any]:
    """Read a split manifest and verify its stored ``split_id``."""

    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"split manifest not found: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"cannot read split manifest {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"split manifest {path} must be a JSON object")
    missing = [
        key
        for key in ("dataset", "dataset_version", "split", "roles")
        if key not in payload
    ]
    if missing:
        raise ValueError(f"split manifest {path} missing keys: {missing}")
    roles = payload["roles"]
    try:
        _validate_roles(roles)
    except ValueError as exc:
        raise ValueError(f"invalid split manifest {path}: {exc}") from exc
    recomputed = split_digest(
        str(payload["dataset"]),
        str(payload["dataset_version"]),
        str(payload["split"]),
        roles,
    )
    stored = str(payload.get("split_id", ""))
    if stored != recomputed:
        raise ValueError(
            f"split manifest id mismatch in {path}: stored {stored or '<missing>'}, "
            f"computed {recomputed}"
        )
    return payload


def load_split_version(config: Any) -> dict[str, Any]:
    """Load the materialized split named by ``config.split_version``."""

    split_id = str(getattr(config, "split_version", "") or "")
    if not split_id:
        raise ValueError("data.split_version is empty")
    path = split_version_path(config.name, config.version, config.split, split_id)
    if not path.is_file():
        raise FileNotFoundError(
            f"split version {split_id} not found for "
            f"{config.name}@{config.version}/{config.split} (expected {path})"
        )
    payload = load_split_manifest(path)
    expected = (str(config.name), str(config.version), str(config.split))
    actual = (
        str(payload["dataset"]),
        str(payload["dataset_version"]),
        str(payload["split"]),
    )
    if actual != expected:
        raise ValueError(
            f"split manifest {path} is for {actual[0]}@{actual[1]}/{actual[2]}, "
            f"not {expected[0]}@{expected[1]}/{expected[2]}"
        )
    return payload

"""Dataset provenance cards: runtime verification before a dataset is used.

A card at ``input/datasets/<name>/<version>.yaml`` declares which bytes a dataset
version means. When the card names a manifest (``manifest`` +
``manifest_sha256`` under ``$DLEF_DATA_ROOT``), ``build_dataset`` verifies the
hash on every load and fails fast if the bytes changed under an existing
version. Generated/in-memory datasets leave both fields empty.

Never overwrite a dataset version in place: fix the data under a new version
and a new card. Cards carry ``status: active | deprecated`` (default
``active``); only the lifecycle tool (``core/tools/datasets.py deprecate``)
changes ``status``, never the manifest hash or provenance.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .paths import data_root

ROOT = Path(__file__).resolve().parents[2]
INPUT_ROOT = ROOT / "input"

# status values returned by check_dataset_card
OK = "ok"
MISSING_CARD = "missing_card"
INVALID_CARD = "invalid_card"
MISSING_MANIFEST = "missing_manifest"
MISMATCH = "mismatch"
NO_DATA_ROOT = "no_data_root"


class DatasetCardError(ValueError):
    pass


@dataclass
class DatasetCardCheck:
    status: str
    message: str = ""
    card: dict[str, Any] = field(default_factory=dict)


def card_path(name: str, version: str, input_dir: str | Path | None = None) -> Path:
    base = Path(input_dir) if input_dir is not None else INPUT_ROOT
    return base / "datasets" / name / f"{version}.yaml"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_dataset_card(
    name: str, version: str, input_dir: str | Path | None = None
) -> DatasetCardCheck:
    """Check that the card exists and still matches the bytes on disk."""

    path = card_path(name, version, input_dir)
    if not path.is_file():
        return DatasetCardCheck(
            MISSING_CARD,
            f"dataset card missing: input/datasets/{name}/{version}.yaml "
            "(record the manifest path+sha256 and split counts)",
        )
    try:
        payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError) as exc:
        return DatasetCardCheck(INVALID_CARD, f"dataset card unreadable: {exc}")
    if not isinstance(payload, dict):
        return DatasetCardCheck(INVALID_CARD, f"dataset card is not a mapping: {path}")
    card_name = str(payload.get("name", name))
    card_version = str(payload.get("version", version))
    if card_name != name or card_version != version:
        return DatasetCardCheck(
            INVALID_CARD,
            f"dataset card {path} declares {card_name}@{card_version}, "
            f"expected {name}@{version}",
            payload,
        )
    status = str(payload.get("status", "active"))
    if status not in {"active", "deprecated"}:
        return DatasetCardCheck(
            INVALID_CARD,
            f"dataset card {path} has invalid status {status!r}",
            payload,
        )
    rel = str(payload.get("manifest", "") or "")
    expected = str(payload.get("manifest_sha256", "") or "")
    if not rel and not expected:
        # generated / in-memory dataset: no on-disk manifest to pin
        return DatasetCardCheck(OK, "", payload)
    if not rel or not expected:
        return DatasetCardCheck(
            INVALID_CARD,
            f"dataset card {path} must set both manifest and manifest_sha256 "
            "(or leave both empty for generated data)",
            payload,
        )
    try:
        root = data_root()
    except RuntimeError:
        return DatasetCardCheck(
            NO_DATA_ROOT,
            "DLEF_DATA_ROOT not set; skipped dataset manifest hash check",
            payload,
        )
    manifest_file = root / rel
    if not manifest_file.is_file():
        return DatasetCardCheck(
            MISSING_MANIFEST,
            f"dataset card points to a missing manifest: {rel}",
            payload,
        )
    if _sha256(manifest_file) != expected:
        return DatasetCardCheck(
            MISMATCH,
            f"dataset manifest hash mismatch for {name}@{version}: {rel} changed "
            "since the card was written; create a new version instead of "
            "overwriting the old one",
            payload,
        )
    return DatasetCardCheck(OK, "", payload)


def verify_dataset_card(
    name: str, version: str, input_dir: str | Path | None = None
) -> dict[str, Any]:
    """Raise ``DatasetCardError`` unless the card exists and the manifest matches."""

    check = check_dataset_card(name, version, input_dir)
    if check.status == NO_DATA_ROOT:
        raise DatasetCardError(
            f"DLEF_DATA_ROOT not set; cannot verify dataset manifest for {name}@{version}"
        )
    if check.status != OK:
        raise DatasetCardError(check.message)
    return check.card

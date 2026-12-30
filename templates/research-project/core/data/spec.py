"""Dataset bundle + immutable DataSpec construction.

``DataSpec.version`` names the dataset version (``<name>@<config.version>``),
matching the dataset card path ``input/datasets/<name>/<version>.yaml``. The
synthetic placeholder's split membership varies with seed/size; that identity
lives in ``DataSpec.splits`` plus the provenance recipe digest, and is hashed
by ``data_spec_digest`` into the run manifest's ``data_digests`` (a real
project should put ``dataset_version + split_id + transform_id`` into its spec).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Mapping

from dlef.contracts import DataSpec

from ..config import DataConfig


@dataclass(frozen=True)
class DataBundle:
    dataset: Any
    spec: DataSpec


def make_spec(
    config: DataConfig,
    role: str,
    transform_name: str,
    n: int,
    splits: Mapping[str, str],
    *,
    split_id: str = "",
) -> DataSpec:
    recipe = {
        "dataset": config.name,
        "dataset_version": config.version,
        "split": config.split,
        "split_version": getattr(config, "split_version", ""),
        "role": role,
        "data_seed": config.seed,
        "n": n,
        "noise": config.noise,
        "transform": transform_name,
    }
    payload = json.dumps(recipe, sort_keys=True, separators=(",", ":")).encode("utf-8")
    digest = hashlib.sha256(payload).hexdigest()[:16]
    return DataSpec(
        name=config.name,
        version=f"{config.name}@{config.version}",
        schema={"x": "float32[n,1]", "y": "float32[n,1]"},
        splits=dict(splits),
        transform=transform_name,
        stats={"n": n},
        provenance={
            "recipe": recipe,
            "recipe_digest": digest,
            "role": role,
            "split": config.split,
            "data_seed": config.seed,
            "split_id": split_id,
        },
    )

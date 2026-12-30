from __future__ import annotations

import torch
from torch.utils.data import Dataset

from ...config import DataConfig
from ..spec import DataBundle, make_spec
from ..splits import (
    load_split_version,
    make_split,
    membership_ids,
    membership_ids_from_roles,
    role_seed,
)
from ..transforms.base import Transform


class RegressionDataset(Dataset):
    """Synthetic 1-D regression samples, optionally transformed."""

    def __init__(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        transform: Transform | None = None,
    ) -> None:
        self.x = x
        self.y = y
        self.transform = transform

    def __len__(self) -> int:
        return int(self.x.shape[0])

    def __getitem__(self, index: int):
        sample = {"x": self.x[index], "y": self.y[index]}
        return self.transform.fn(sample) if self.transform is not None else sample


def build_regression(
    config: DataConfig,
    role: str,
    transform: Transform,
) -> DataBundle:
    split_id = ""
    if config.split_version:
        # Materialized split version: the loader verifies the split manifest id
        # (content-addressed) and takes the role membership from that file.
        payload = load_split_version(config)
        roles = payload["roles"]
        indices = {
            name: [int(item) for item in ids] for name, ids in roles.items()
        }
        split_ids = membership_ids_from_roles(
            config.name, config.version, config.split, roles
        )
        split_id = str(payload["split_id"])
    else:
        indices = make_split(
            config.split,
            config.n_train,
            config.n_val,
            config.n_test,
            config.seed,
        )
        split_ids = membership_ids(
            config.split, indices, config.seed, config.version
        )
    if role not in indices:
        raise ValueError(
            f"unknown data role: {role!r}; available: {sorted(indices)}"
        )
    selected = indices[role]

    generator = torch.Generator().manual_seed(role_seed(config.seed, role))
    x = torch.randn(len(selected), 1, generator=generator)
    y = 2.0 * x + 1.0 + config.noise * torch.randn(
        len(selected), 1, generator=generator
    )

    dataset = RegressionDataset(x, y, transform)
    spec = make_spec(
        config,
        role,
        transform.name,
        len(selected),
        split_ids,
        split_id=split_id,
    )
    return DataBundle(dataset=dataset, spec=spec)

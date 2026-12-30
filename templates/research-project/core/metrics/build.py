from __future__ import annotations

from typing import Callable, Sequence

from dlef.contracts import Metric
from ..source_digest import source_digest
from .mae import build_mae

BUILDERS: dict[str, Callable[[], Metric]] = {
    "mae": build_mae,
}


def _builder(name: str) -> Callable[[], Metric]:
    try:
        return BUILDERS[name]
    except KeyError as exc:
        raise ValueError(
            f"unknown metric: {name!r}; available: {sorted(BUILDERS)}"
        ) from exc


def build_metrics(names: Sequence[str]) -> dict[str, Metric]:
    return {name: _builder(name)() for name in names}


def metric_source_digests(names: Sequence[str]) -> dict[str, str]:
    """Content digests of the metric implementations selected by ``names``."""

    return {name: source_digest(_builder(name)) for name in names}

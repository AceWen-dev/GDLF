"""Benchmark manifest construction from the frozen test split.

The test membership is part of ``DataSpec.splits``; the metric protocol comes
from ``ProjectConfig.benchmark``. Both are hashed into the benchmark id, along
with the source digests of the eval transform and metric implementations, so
changing the test set, eval transform, metric version, evaluator version or
evaluator code creates a new benchmark instead of silently changing an old one.
"""

from __future__ import annotations

from dlef.benchmark import BenchmarkSpec
from dlef.contracts import DataSpec

from ..config import ProjectConfig
from ..metrics.build import metric_source_digests
from .build import transform_source_digest


def build_benchmark(config: ProjectConfig, test_spec: DataSpec) -> BenchmarkSpec:
    try:
        membership_digest = test_spec.splits["test"]
    except KeyError as exc:
        raise ValueError("DataSpec has no 'test' split; cannot build a benchmark") from exc

    return BenchmarkSpec(
        name=config.benchmark.name,
        dataset=config.data.name,
        dataset_version=config.data.version,
        split="test",
        membership_digest=membership_digest,
        label_version=config.benchmark.label_version,
        transform=config.data.eval_transform,
        metrics={
            name: config.benchmark.metric_versions[name] for name in config.metrics
        },
        aggregation=config.benchmark.aggregation,
        thresholds=dict(config.benchmark.thresholds),
        evaluator_version=config.benchmark.evaluator_version,
        transform_digest=transform_source_digest(config.data.eval_transform),
        metric_digests=metric_source_digests(config.metrics),
    )

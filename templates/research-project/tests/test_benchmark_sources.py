from __future__ import annotations

import dataclasses
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from dlef.config import load_config

from core.config import ProjectConfig
from core.data import build_benchmark, build_dataset
from core.tools import audit_data, check

ROOT = Path(__file__).resolve().parents[1]

try:
    import torch  # noqa: F401

    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


@unittest.skipUnless(TORCH_AVAILABLE, "torch is not installed")
class BenchmarkSourceAuditTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = load_config(
            ROOT / "input" / "configs" / "base.yaml", ProjectConfig
        )
        test_spec = build_dataset(
            self.config.schema.data, "test", "identity"
        ).spec
        self.spec = build_benchmark(self.config.schema, test_spec)
        self.brief = {
            "primary_metric": "mae",
            "benchmark": {
                "name": "synthetic-test-v1",
                "label_version": "v1",
            },
        }

    def test_check_passes_with_current_source(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "input" / "benchmarks" / "synthetic-test-v1.json"
            self.spec.save(path)
            errors: list[str] = []
            with mock.patch.object(check, "ROOT", root):
                loaded = check._check_benchmark(
                    self.brief, self.config, errors, []
                )
            self.assertEqual(errors, [])
            self.assertIsNotNone(loaded)

    def test_check_detects_source_drift(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "input" / "benchmarks" / "synthetic-test-v1.json"
            dataclasses.replace(
                self.spec,
                transform_digest="sha256:" + "0" * 64,
            ).save(path)
            errors: list[str] = []
            with mock.patch.object(check, "ROOT", root):
                check._check_benchmark(self.brief, self.config, errors, [])
            self.assertTrue(
                any("eval transform source changed" in item for item in errors),
                errors,
            )

            dataclasses.replace(
                self.spec,
                metric_digests={"mae": "sha256:" + "0" * 64},
            ).save(path)
            errors = []
            with mock.patch.object(check, "ROOT", root):
                check._check_benchmark(self.brief, self.config, errors, [])
            self.assertTrue(
                any("metric source changed" in item for item in errors),
                errors,
            )

    def test_check_rejects_legacy_manifest_without_digests(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "input" / "benchmarks" / "synthetic-test-v1.json"
            dataclasses.replace(
                self.spec, transform_digest="", metric_digests={}
            ).save(path)
            errors: list[str] = []
            with mock.patch.object(check, "ROOT", root):
                check._check_benchmark(self.brief, self.config, errors, [])
            self.assertTrue(
                any("no source digests" in item for item in errors), errors
            )

    def test_audit_detects_metric_source_drift(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "input" / "benchmarks" / "synthetic-test-v1.json"
            self.spec.save(path)
            errors: list[str] = []
            warnings: list[str] = []
            audit_data._audit_benchmark_sources(
                self.config.schema,
                self.brief,
                errors,
                warnings,
                input_root=root,
            )
            self.assertEqual(errors, [], warnings)

            dataclasses.replace(
                self.spec,
                metric_digests={"mae": "sha256:" + "0" * 64},
            ).save(path)
            errors, warnings = [], []
            audit_data._audit_benchmark_sources(
                self.config.schema,
                self.brief,
                errors,
                warnings,
                input_root=root,
            )
            self.assertTrue(
                any("metric source changed" in item for item in errors), errors
            )


if __name__ == "__main__":
    unittest.main()

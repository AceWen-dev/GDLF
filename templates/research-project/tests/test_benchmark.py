from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

try:
    from dlef.benchmark import BenchmarkSpec
    from dlef.config import load_config
    from core.config import BenchmarkConfig, DataConfig, ProjectConfig
    from core.data import build_benchmark, build_dataset

    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

ROOT = Path(__file__).resolve().parents[1]


def make_config(
    *,
    n_train: int = 8,
    n_val: int = 4,
    n_test: int = 2,
    version: str = "synthetic",
    metric_version: str = "v1",
) -> ProjectConfig:
    return ProjectConfig(
        data=DataConfig(
            n_train=n_train,
            n_val=n_val,
            n_test=n_test,
            version=version,
        ),
        benchmark=BenchmarkConfig(metric_versions={"mae": metric_version}),
        metrics=["mae"],
    )


@unittest.skipUnless(TORCH_AVAILABLE, "torch is not installed")
class BenchmarkTests(unittest.TestCase):
    def test_benchmark_ids_are_stable_and_separated(self) -> None:
        config = make_config()
        test_spec = build_dataset(config.data, "test", "identity").spec
        benchmark = build_benchmark(config, test_spec)

        self.assertTrue(benchmark.test_set_id.startswith("sha256:"))
        self.assertTrue(benchmark.benchmark_id.startswith("sha256:"))

        # Growing train does not change the frozen test set.
        bigger = make_config(n_train=16)
        bigger_test = build_dataset(bigger.data, "test", "identity").spec
        bigger_benchmark = build_benchmark(bigger, bigger_test)
        self.assertEqual(benchmark.test_set_id, bigger_benchmark.test_set_id)
        self.assertEqual(benchmark.benchmark_id, bigger_benchmark.benchmark_id)

        # Changing the test membership changes both ids.
        more_test = make_config(n_test=3)
        more_test_spec = build_dataset(more_test.data, "test", "identity").spec
        more_test_benchmark = build_benchmark(more_test, more_test_spec)
        self.assertNotEqual(benchmark.test_set_id, more_test_benchmark.test_set_id)
        self.assertNotEqual(benchmark.benchmark_id, more_test_benchmark.benchmark_id)

        # Changing only the metric protocol changes only the benchmark id.
        metric_v2 = make_config(metric_version="v2")
        metric_test_spec = build_dataset(metric_v2.data, "test", "identity").spec
        metric_benchmark = build_benchmark(metric_v2, metric_test_spec)
        self.assertEqual(benchmark.test_set_id, metric_benchmark.test_set_id)
        self.assertNotEqual(benchmark.benchmark_id, metric_benchmark.benchmark_id)

    def test_save_and_load(self) -> None:
        config = make_config()
        test_spec = build_dataset(config.data, "test", "identity").spec
        benchmark = build_benchmark(config, test_spec)

        with tempfile.TemporaryDirectory() as tmp:
            path = benchmark.save(Path(tmp) / "benchmark.json")
            loaded = BenchmarkSpec.load(path)
            self.assertEqual(loaded.benchmark_id, benchmark.benchmark_id)
            self.assertEqual(loaded.test_set_id, benchmark.test_set_id)
            self.assertEqual(loaded.name, "synthetic-test-v1")

    def test_build_benchmark_pins_source_digests(self) -> None:
        config = make_config()
        test_spec = build_dataset(config.data, "test", "identity").spec
        benchmark = build_benchmark(config, test_spec)
        self.assertTrue(benchmark.transform_digest.startswith("sha256:"))
        self.assertEqual(set(benchmark.metric_digests), {"mae"})
        self.assertTrue(benchmark.metric_digests["mae"].startswith("sha256:"))
        again = build_benchmark(
            config, build_dataset(config.data, "test", "identity").spec
        )
        self.assertEqual(benchmark.benchmark_id, again.benchmark_id)

    def test_code_change_without_version_bump_changes_benchmark_id(self) -> None:
        from core.metrics import build as metrics_build

        config = make_config()
        test_spec = build_dataset(config.data, "test", "identity").spec
        base = build_benchmark(config, test_spec)
        with tempfile.TemporaryDirectory() as tmp:
            impl = Path(tmp) / "mae.py"
            source = "def build_fake():\n    return None\n"
            impl.write_text(source, encoding="utf-8")
            namespace: dict[str, object] = {}
            exec(compile(source, str(impl), "exec"), namespace)
            with mock.patch.dict(
                metrics_build.BUILDERS, {"mae": namespace["build_fake"]}
            ):
                changed = build_benchmark(config, test_spec)
                self.assertEqual(changed.test_set_id, base.test_set_id)
                self.assertEqual(changed.metrics, base.metrics)  # version unchanged
                self.assertEqual(changed.transform_digest, base.transform_digest)
                self.assertNotEqual(
                    changed.metric_digests["mae"], base.metric_digests["mae"]
                )
                self.assertNotEqual(changed.benchmark_id, base.benchmark_id)

                impl.write_text(
                    "def build_fake():\n    return None  # edited\n",
                    encoding="utf-8",
                )
                namespace2: dict[str, object] = {}
                exec(
                    compile(impl.read_text(encoding="utf-8"), str(impl), "exec"),
                    namespace2,
                )
                with mock.patch.dict(
                    metrics_build.BUILDERS, {"mae": namespace2["build_fake"]}
                ):
                    edited = build_benchmark(config, test_spec)
                self.assertNotEqual(edited.benchmark_id, changed.benchmark_id)

    def test_frozen_template_benchmark_matches_current_source(self) -> None:
        config = load_config(
            ROOT / "input" / "configs" / "base.yaml", ProjectConfig
        )
        test_spec = build_dataset(config.schema.data, "test", "identity").spec
        current = build_benchmark(config.schema, test_spec)
        stored = BenchmarkSpec.load(
            ROOT / "input" / "benchmarks" / "synthetic-test-v1.json"
        )
        self.assertEqual(stored.benchmark_id, current.benchmark_id)


if __name__ == "__main__":
    unittest.main()

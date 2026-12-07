from __future__ import annotations

import io
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from dlef.run import RunStore

from core.experiments import Experiment, ExperimentError, ExperimentRegistry
from core.tools import experiments as experiments_tool


class ExperimentRegistryTests(unittest.TestCase):
    def test_add_and_resolve(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            registry = ExperimentRegistry(Path(tmp) / "experiments.yaml")
            first = registry.add("baseline")
            second = registry.add("ablation-lr", note="learning-rate sweep")
            self.assertEqual((first.id, second.id), (1, 2))
            self.assertEqual(registry.next_id(), 3)
            self.assertEqual(registry.resolve("1").name, "baseline")
            self.assertEqual(registry.resolve("#2").name, "ablation-lr")
            self.assertEqual(registry.resolve("ablation-lr").id, 2)
            with self.assertRaises(ExperimentError):
                registry.resolve("3")
            with self.assertRaises(ExperimentError):
                registry.add("baseline")

    def test_duplicate_ids_and_names_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "experiments.yaml"
            registry = ExperimentRegistry(path)
            with self.assertRaises(ExperimentError):
                registry.save(
                    [Experiment(1, "a"), Experiment(1, "b")]
                )
            with self.assertRaises(ExperimentError):
                registry.save(
                    [Experiment(1, "a"), Experiment(2, "a")]
                )


class ExperimentToolTests(unittest.TestCase):
    def _call(self, *args: str) -> tuple[int, str]:
        output = io.StringIO()
        previous = sys.argv
        sys.argv = ["experiments.py", *args]
        try:
            with redirect_stdout(output):
                code = experiments_tool.main()
        finally:
            sys.argv = previous
        return code, output.getvalue()

    def test_resolve_prints_name_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            registry = Path(tmp) / "experiments.yaml"
            ExperimentRegistry(registry).add("v11-ranksim")
            code, output = self._call("--registry", str(registry), "resolve", "#1")
            self.assertEqual(code, 0)
            self.assertEqual(output.strip(), "v11-ranksim")

    def test_backfill_orders_by_first_run_and_skips_eval_groups(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runs_root = root / "runs"
            store = RunStore(runs_root)
            first = store.create(
                project="p", experiment="exp-late", config_digest="a" * 64, seed=1
            )
            first.manifest.started_at = "2026-12-02T00:00:00+00:00"
            first.write_manifest()
            second = store.create(
                project="p", experiment="exp-early", config_digest="b" * 64, seed=1
            )
            second.manifest.started_at = "2026-12-01T00:00:00+00:00"
            second.write_manifest()
            store.create(
                project="p",
                experiment="exp-early-eval",
                config_digest="c" * 64,
                seed=1,
            )
            registry = root / "experiments.yaml"

            code, output = self._call(
                "--registry",
                str(registry),
                "--runs",
                str(runs_root),
                "backfill",
            )
            self.assertEqual(code, 0)
            self.assertIn("dry-run", output)
            self.assertFalse(registry.exists())

            code, _ = self._call(
                "--registry",
                str(registry),
                "--runs",
                str(runs_root),
                "backfill",
                "--apply",
            )
            self.assertEqual(code, 0)
            entries = ExperimentRegistry(registry).load()
            self.assertEqual(
                [(entry.id, entry.name) for entry in entries],
                [(1, "exp-early"), (2, "exp-late")],
            )


if __name__ == "__main__":
    unittest.main()

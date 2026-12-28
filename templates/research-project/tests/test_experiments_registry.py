from __future__ import annotations

import io
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

from dlef.run import RunStore

from core.experiments import Experiment, ExperimentError, ExperimentRegistry
from core.tools import configs as configs_tool
from core.tools import experiments as experiments_tool

ROOT = Path(__file__).resolve().parents[1]


class ExperimentRegistryTests(unittest.TestCase):
    def test_add_and_resolve(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            registry = ExperimentRegistry(Path(tmp) / "experiments.yaml")
            first = registry.add("baseline")
            second = registry.add("ablation-lr", note="learning-rate sweep")
            self.assertEqual((first.id, second.id), (1, 2))
            self.assertEqual(first.directory_name(), "0001-baseline")
            self.assertEqual(second.directory_name(), "0002-ablation-lr")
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


class ConfigDirectoryTests(unittest.TestCase):
    """Config dirs carry the experiment id as a zero-padded prefix."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        (self.root / "input" / "configs" / "experiments").mkdir(parents=True)
        self.registry_path = self.root / "input" / "experiments.yaml"
        ExperimentRegistry(self.registry_path).add("baseline")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _write_config(self, directory: str, experiment: str = "baseline") -> None:
        base = (ROOT / "input" / "configs" / "base.yaml").read_text(encoding="utf-8")
        lines = [
            f"experiment: {experiment}" if line.startswith("experiment:") else line
            for line in base.splitlines()
        ]
        target = (
            self.root / "input" / "configs" / "experiments" / directory / "v.yaml"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def _call(self, *args: str) -> tuple[int, str]:
        output = io.StringIO()
        previous = sys.argv
        sys.argv = ["configs.py", *args]
        try:
            with mock.patch.object(configs_tool, "ROOT", self.root), mock.patch.object(
                configs_tool,
                "ExperimentRegistry",
                lambda: ExperimentRegistry(self.registry_path),
            ):
                with redirect_stdout(output):
                    code = configs_tool.main()
        finally:
            sys.argv = previous
        return code, output.getvalue()

    def test_parse_experiment_dir(self) -> None:
        self.assertEqual(
            configs_tool._parse_experiment_dir("0002-ablation-lr"),
            ("ablation-lr", 2),
        )
        self.assertEqual(
            configs_tool._parse_experiment_dir("ablation-lr"), ("ablation-lr", None)
        )

    def test_prefixed_directory_passes_check(self) -> None:
        self._write_config("0001-baseline")
        code, output = self._call("list", "--check")
        self.assertEqual(code, 0, output)
        self.assertIn("#1", output)

    def test_unprefixed_directory_fails_check(self) -> None:
        self._write_config("baseline")
        code, output = self._call("list", "--check")
        self.assertEqual(code, 1)
        self.assertIn("must carry the experiment id", output)

    def test_mismatched_prefix_fails_check(self) -> None:
        self._write_config("0002-baseline")
        code, output = self._call("list", "--check")
        self.assertEqual(code, 1)
        self.assertIn("!= registry", output)

    def test_archived_experiment_fails_check(self) -> None:
        self._write_config("0001-baseline")
        ExperimentRegistry(self.registry_path).save(
            [Experiment(id=1, name="baseline", status="archived")]
        )
        code, output = self._call("list", "--check")
        self.assertEqual(code, 1)
        self.assertIn("must use an active experiment", output)

    def test_rename_plans_and_applies(self) -> None:
        self._write_config("baseline")
        (self.root / "input" / "configs" / "experiments" / "misc").mkdir()

        code, output = self._call("rename")
        self.assertEqual(code, 0)
        self.assertIn("baseline -> 0001-baseline", output)
        self.assertIn("skip misc", output)
        self.assertTrue(
            (self.root / "input" / "configs" / "experiments" / "baseline").is_dir()
        )

        code, _ = self._call("rename", "--apply")
        self.assertEqual(code, 0)
        experiments = self.root / "input" / "configs" / "experiments"
        self.assertFalse((experiments / "baseline").exists())
        self.assertTrue((experiments / "0001-baseline" / "v.yaml").is_file())


if __name__ == "__main__":
    unittest.main()

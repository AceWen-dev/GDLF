from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

try:
    import torch  # noqa: F401

    from core.config import DataConfig
    from core.data import build_dataset
    from core.data.splits import (
        load_split_manifest,
        load_split_version,
        membership_ids_from_roles,
        split_digest,
        write_split_version,
    )

    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


@unittest.skipUnless(TORCH_AVAILABLE, "torch is not installed")
class SplitVersionTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self._old_root = os.environ.get("DLEF_DATA_ROOT")
        os.environ["DLEF_DATA_ROOT"] = str(self.root)

    def tearDown(self) -> None:
        if self._old_root is None:
            os.environ.pop("DLEF_DATA_ROOT", None)
        else:
            os.environ["DLEF_DATA_ROOT"] = self._old_root
        self._tmp.cleanup()

    def _write(self, roles: dict[str, list]) -> tuple[Path, dict]:
        return write_split_version(
            dataset="regression",
            dataset_version="synthetic",
            split="holdout",
            roles=roles,
        )

    def test_digest_and_manifest_roundtrip(self) -> None:
        roles = {"train": [0, 1, 2], "val": [3, 4], "test": [5, 6]}
        path, payload = self._write(roles)
        self.assertTrue(path.is_file())
        self.assertEqual(payload["split_id"], split_digest("regression", "synthetic", "holdout", roles))
        loaded = load_split_manifest(path)
        self.assertEqual(loaded["split_id"], payload["split_id"])
        # same membership in another role order -> same path/id; idempotent
        again_path, again = self._write(
            {"test": [5, 6], "val": [3, 4], "train": [0, 1, 2]}
        )
        self.assertEqual(again_path, path)
        self.assertEqual(again["split_id"], payload["split_id"])

    def test_tampered_manifest_is_rejected(self) -> None:
        path, _ = self._write({"train": [0, 1], "val": [2], "test": [3]})
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["roles"]["train"] = [0, 1, 2]
        path.write_text(json.dumps(payload), encoding="utf-8")
        with self.assertRaises(ValueError):
            load_split_manifest(path)

    def test_overlapping_or_duplicate_roles_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self._write({"train": [0, 1], "test": [1]})
        with self.assertRaises(ValueError):
            self._write({"train": [0, 0], "test": [1]})
        with self.assertRaises(ValueError):
            self._write({"train": []})

    def test_load_split_version_matches_config(self) -> None:
        _, payload = self._write({"train": [0, 1], "val": [2], "test": [3]})
        config = DataConfig(
            n_train=2, n_val=1, n_test=1, split_version=payload["split_id"]
        )
        loaded = load_split_version(config)
        self.assertEqual(loaded["split_id"], payload["split_id"])
        missing = DataConfig(
            n_train=2,
            n_val=1,
            n_test=1,
            split_version="sha256:" + "0" * 64,
        )
        with self.assertRaises(FileNotFoundError):
            load_split_version(missing)

    def test_build_dataset_uses_materialized_split(self) -> None:
        roles = {"train": [0, 1, 2], "val": [3, 4], "test": [5, 6]}
        _, payload = self._write(roles)
        config = DataConfig(
            n_train=3,
            n_val=2,
            n_test=2,
            split_version=payload["split_id"],
        )
        train = build_dataset(config, "train", "identity")
        test = build_dataset(config, "test", "identity")
        self.assertEqual(len(train.dataset), 3)
        self.assertEqual(len(test.dataset), 2)
        self.assertEqual(train.spec.provenance["split_id"], payload["split_id"])
        expected_test_id = membership_ids_from_roles(
            "regression", "synthetic", "holdout", roles
        )["test"]
        self.assertEqual(test.spec.splits["test"], expected_test_id)

    def test_train_membership_change_keeps_test_membership_id(self) -> None:
        _, first = self._write({"train": [0, 1, 2], "val": [3, 4], "test": [5, 6]})
        _, second = self._write({"train": [0, 1], "val": [3, 4], "test": [5, 6]})
        self.assertNotEqual(first["split_id"], second["split_id"])
        first_ids = membership_ids_from_roles(
            "regression", "synthetic", "holdout", first["roles"]
        )
        second_ids = membership_ids_from_roles(
            "regression", "synthetic", "holdout", second["roles"]
        )
        self.assertEqual(first_ids["test"], second_ids["test"])
        self.assertNotEqual(first_ids["train"], second_ids["train"])

    def test_build_dataset_fails_on_tampered_split(self) -> None:
        path, payload = self._write({"train": [0, 1], "val": [2], "test": [3]})
        data = json.loads(path.read_text(encoding="utf-8"))
        data["roles"]["val"] = [2, 99]
        path.write_text(json.dumps(data), encoding="utf-8")
        config = DataConfig(
            n_train=2, n_val=1, n_test=1, split_version=payload["split_id"]
        )
        with self.assertRaises(ValueError):
            build_dataset(config, "train", "identity")


if __name__ == "__main__":
    unittest.main()

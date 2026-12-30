from __future__ import annotations

import hashlib
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import yaml

try:
    import torch  # noqa: F401

    from core.config import DataConfig
    from core.data import build_dataset, cards

    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


@unittest.skipUnless(TORCH_AVAILABLE, "torch is not installed")
class DatasetCardTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.input_dir = self.root / "input"
        self.data_dir = self.root / "data"
        self.input_dir.mkdir(parents=True)
        self.data_dir.mkdir()
        self._old_root = os.environ.get("DLEF_DATA_ROOT")
        os.environ["DLEF_DATA_ROOT"] = str(self.data_dir)

    def tearDown(self) -> None:
        if self._old_root is None:
            os.environ.pop("DLEF_DATA_ROOT", None)
        else:
            os.environ["DLEF_DATA_ROOT"] = self._old_root
        self._tmp.cleanup()

    def _write_card(self, name: str, version: str, **fields) -> Path:
        path = self.input_dir / "datasets" / name / f"{version}.yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            yaml.safe_dump({"name": name, "version": version, **fields}),
            encoding="utf-8",
        )
        return path

    def test_generated_card_is_ok_without_manifest(self) -> None:
        self._write_card("ds", "v1")
        check = cards.check_dataset_card("ds", "v1", self.input_dir)
        self.assertEqual(check.status, cards.OK)

    def test_missing_card_fails(self) -> None:
        check = cards.check_dataset_card("ds", "v1", self.input_dir)
        self.assertEqual(check.status, cards.MISSING_CARD)
        with self.assertRaises(cards.DatasetCardError):
            cards.verify_dataset_card("ds", "v1", self.input_dir)

    def test_manifest_hash_ok_and_mismatch(self) -> None:
        manifest = self.data_dir / "curated" / "ds" / "v1" / "manifest.json"
        manifest.parent.mkdir(parents=True)
        manifest.write_bytes(b'{"rows": 2}')
        digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
        self._write_card(
            "ds",
            "v1",
            manifest="curated/ds/v1/manifest.json",
            manifest_sha256=digest,
        )
        self.assertEqual(
            cards.check_dataset_card("ds", "v1", self.input_dir).status, cards.OK
        )

        manifest.write_bytes(b'{"rows": 3}')  # in-place edit under the same version
        check = cards.check_dataset_card("ds", "v1", self.input_dir)
        self.assertEqual(check.status, cards.MISMATCH)
        self.assertIn("hash mismatch", check.message)
        with self.assertRaises(cards.DatasetCardError):
            cards.verify_dataset_card("ds", "v1", self.input_dir)

    def test_manifest_hash_without_data_root(self) -> None:
        os.environ.pop("DLEF_DATA_ROOT", None)
        self._write_card(
            "ds", "v1", manifest="x.json", manifest_sha256="a" * 64
        )
        check = cards.check_dataset_card("ds", "v1", self.input_dir)
        self.assertEqual(check.status, cards.NO_DATA_ROOT)

    def test_build_dataset_fails_fast_on_missing_card(self) -> None:
        with mock.patch.object(cards, "INPUT_ROOT", self.input_dir):
            with self.assertRaises(cards.DatasetCardError):
                build_dataset(
                    DataConfig(n_train=4, n_val=2, n_test=2), "train", "identity"
                )


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import hashlib
import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

import yaml

from core.tools import datasets as datasets_tool


class DatasetsToolTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.data_dir = self.root / "data"
        self.project_dir = self.root / "project"
        self.data_dir.mkdir()
        self.project_dir.mkdir()
        self._old_root = os.environ.get("DLEF_DATA_ROOT")
        os.environ["DLEF_DATA_ROOT"] = str(self.data_dir)
        self.v1_dir = self.data_dir / "curated" / "frames" / "v1"
        (self.v1_dir / "images").mkdir(parents=True)
        (self.v1_dir / "rows.json").write_text('[{"id": 1}]', encoding="utf-8")
        (self.v1_dir / "images" / "a.bin").write_bytes(b"image-a")

    def tearDown(self) -> None:
        if self._old_root is None:
            os.environ.pop("DLEF_DATA_ROOT", None)
        else:
            os.environ["DLEF_DATA_ROOT"] = self._old_root
        self._tmp.cleanup()

    def _call(self, *args: str) -> tuple[int, str]:
        output = io.StringIO()
        errors = io.StringIO()
        previous = sys.argv
        sys.argv = ["datasets.py", *args]
        try:
            with mock.patch.object(datasets_tool, "ROOT", self.project_dir):
                with redirect_stdout(output), redirect_stderr(errors):
                    code = datasets_tool.main()
        finally:
            sys.argv = previous
        return code, output.getvalue() + errors.getvalue()

    def _create(self, version: str = "v1") -> Path:
        code, output = self._call(
            "create",
            "--name",
            "frames",
            "--version",
            version,
            "--rows",
            "3",
            "--source",
            "unit test",
            "--split-counts",
            "train=2,val=1",
        )
        self.assertEqual(code, 0, output)
        return self.project_dir / "input" / "datasets" / "frames" / f"{version}.yaml"

    def test_create_writes_manifest_and_card(self) -> None:
        card_path = self._create()
        card = yaml.safe_load(card_path.read_text(encoding="utf-8"))
        self.assertEqual(card["name"], "frames")
        self.assertEqual(card["version"], "v1")
        self.assertEqual(card["status"], "active")
        self.assertEqual(card["rows"], 3)
        self.assertEqual(card["splits"], {"train": 2, "val": 1})
        self.assertEqual(card["manifest"], "curated/frames/v1/manifest.json")
        manifest_path = self.v1_dir / "manifest.json"
        self.assertEqual(
            card["manifest_sha256"],
            hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        )
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        paths = [entry["path"] for entry in manifest["files"]]
        self.assertEqual(paths, ["images/a.bin", "rows.json"])

        # immutable: re-creating the same version refuses
        code, output = self._call("create", "--name", "frames", "--version", "v1")
        self.assertEqual(code, 2)
        self.assertIn("immutable", output + "")

    def test_list_verify_and_deprecate(self) -> None:
        self._create()
        code, output = self._call("list")
        self.assertEqual(code, 0)
        self.assertIn("| frames | v1 | active | 3 |", output)

        code, output = self._call("verify")
        self.assertEqual(code, 0, output)
        self.assertIn("OK   frames@v1", output)

        (self.v1_dir / "rows.json").write_text('[{"id": 2}]', encoding="utf-8")
        code, output = self._call("verify")
        self.assertEqual(code, 1)
        self.assertIn("hash changed: rows.json", output)

        (self.v1_dir / "rows.json").write_text('[{"id": 1}]', encoding="utf-8")
        code, output = self._call("deprecate", "--name", "frames", "--version", "v1")
        self.assertEqual(code, 0)
        self.assertIn("deprecated", output)
        card = yaml.safe_load(
            (self.project_dir / "input" / "datasets" / "frames" / "v1.yaml").read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(card["status"], "deprecated")

    def test_diff_between_versions(self) -> None:
        self._create("v1")
        v2_dir = self.data_dir / "curated" / "frames" / "v2"
        (v2_dir / "images").mkdir(parents=True)
        (v2_dir / "rows.json").write_text('[{"id": 1}, {"id": 2}]', encoding="utf-8")
        (v2_dir / "images" / "a.bin").write_bytes(b"image-a")
        (v2_dir / "images" / "b.bin").write_bytes(b"image-b")
        code, output = self._call(
            "create", "--name", "frames", "--version", "v2", "--rows", "4"
        )
        self.assertEqual(code, 0, output)

        code, output = self._call("diff", "--name", "frames", "v1", "v2")
        self.assertEqual(code, 0, output)
        self.assertIn("rows: 3 -> 4", output)
        self.assertIn("changed file: rows.json", output)
        self.assertIn("added file: images/b.bin", output)

    def test_split_writes_versioned_manifest(self) -> None:
        self._create()
        roles_file = self.root / "roles.json"
        roles_file.write_text(
            json.dumps({"train": ["a", "b"], "val": ["c"], "test": ["d"]}),
            encoding="utf-8",
        )
        code, output = self._call(
            "split",
            "--name",
            "frames",
            "--version",
            "v1",
            "--split",
            "fivefold",
            "--roles-json",
            str(roles_file),
        )
        self.assertEqual(code, 0, output)
        self.assertIn("split_id: sha256:", output)
        split_id = output.split("split_id: ")[1].splitlines()[0]
        path = (
            self.data_dir
            / "splits"
            / "frames"
            / "v1"
            / "fivefold"
            / f"{split_id.split(':', 1)[1]}.json"
        )
        self.assertTrue(path.is_file())
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(payload["split_id"], split_id)
        self.assertEqual(payload["roles"]["train"], ["a", "b"])


if __name__ == "__main__":
    unittest.main()

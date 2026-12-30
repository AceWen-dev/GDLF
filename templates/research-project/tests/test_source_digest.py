from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock


class SourceDigestTests(unittest.TestCase):
    def test_digest_changes_when_imported_helper_changes(self) -> None:
        from core import source_digest as source_digest_module
        from core.source_digest import source_digest

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            impl = root / "core" / "impl.py"
            helper = root / "core" / "helper.py"
            impl.parent.mkdir(parents=True)
            helper.write_text("VALUE = 1\n", encoding="utf-8")
            source = (
                "def build():\n"
                "    from .helper import VALUE\n"
                "    return VALUE\n"
            )
            impl.write_text(source, encoding="utf-8")
            namespace: dict[str, object] = {}
            exec(compile(source, str(impl), "exec"), namespace)
            builder = namespace["build"]
            with mock.patch.object(source_digest_module, "PROJECT_ROOT", root):
                first = source_digest(builder)
                self.assertTrue(first.startswith("sha256:"))
                self.assertEqual(first, source_digest(builder))
                helper.write_text("VALUE = 2\n", encoding="utf-8")
                second = source_digest(builder)
            self.assertNotEqual(first, second)

    def test_missing_source_fails_loudly(self) -> None:
        from core.source_digest import source_digest

        with self.assertRaises(ValueError):
            source_digest(len)


if __name__ == "__main__":
    unittest.main()

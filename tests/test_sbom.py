from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from email.message import Message
from pathlib import Path

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "generate_sbom.py"
_spec = importlib.util.spec_from_file_location("generate_sbom_script", _SCRIPT)
assert _spec is not None and _spec.loader is not None
sbom = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = sbom
_spec.loader.exec_module(sbom)


def _metadata(**fields: object) -> Message:
    message = Message()
    for key, value in fields.items():
        name = key.replace("_", "-")
        for item in value if isinstance(value, list) else [value]:
            message[name] = item
    return message


class LicenseTests(unittest.TestCase):
    def test_prefers_license_expression(self) -> None:
        declared = sbom.declared_license(_metadata(License_Expression="BSD-3-Clause AND MIT"))

        self.assertEqual(declared, ("BSD-3-Clause AND MIT", None))

    def test_accepts_known_ids_compound_expressions_and_license_titles(self) -> None:
        self.assertEqual(sbom.declared_license(_metadata(License="MIT"))[0], "MIT")
        self.assertEqual(
            sbom.declared_license(_metadata(License="MPL-2.0 AND MIT"))[0], "MPL-2.0 AND MIT"
        )
        full_text = "MIT License\n\nCopyright (c) 2022 Example\n\nPermission is hereby granted"
        self.assertEqual(sbom.declared_license(_metadata(License=full_text))[0], "MIT")

    def test_maps_unambiguous_classifier(self) -> None:
        declared = sbom.declared_license(
            _metadata(Classifier=["License :: OSI Approved :: Apache Software License"])
        )

        self.assertEqual(declared, ("Apache-2.0", None))

    def test_ambiguous_license_stays_noassertion_with_comment(self) -> None:
        declared, comment = sbom.declared_license(
            _metadata(License="BSD License", Classifier=["License :: OSI Approved :: BSD License"])
        )

        self.assertEqual(declared, "NOASSERTION")
        self.assertIn("BSD License", comment or "")

    def test_rejects_malformed_expressions(self) -> None:
        for text in ("", "MIT AND", "AND MIT", "MIT XOR Apache-2.0", "Some Custom License"):
            with self.subTest(text=text):
                self.assertFalse(sbom.is_known_spdx_expression(text))


class LicenseTextTests(unittest.TestCase):
    BSD = (
        "Redistributions of source code must retain the above copyright notice. "
        "Redistributions in binary form must reproduce the above copyright notice."
    )

    def test_distinguishes_bsd_variants(self) -> None:
        self.assertEqual(sbom.license_from_texts(self.BSD), "BSD-2-Clause")
        self.assertEqual(
            sbom.license_from_texts(self.BSD + " 3. Neither the name of x may be used"),
            "BSD-3-Clause",
        )

    def test_lgpl_version_scope_comes_from_source_header(self) -> None:
        lgpl = "GNU LESSER GENERAL PUBLIC LICENSE\n Version 3, 29 June 2007"
        later = "# either version 3 of the License, or (at your option) any\n# later version."

        self.assertEqual(sbom.license_from_texts(lgpl, later), "LGPL-3.0-or-later")
        self.assertEqual(sbom.license_from_texts(lgpl, "# version 3 only"), "LGPL-3.0-only")
        self.assertIsNone(sbom.license_from_texts("Some other license"))


class ArtifactTests(unittest.TestCase):
    def test_expands_compressed_wheel_tags(self) -> None:
        tags = sbom.wheel_tags("pynput-1.8.2-py2.py3-none-any.whl")

        self.assertEqual(tags, {"py2-none-any", "py3-none-any"})

    def test_matches_installed_wheel_then_falls_back_to_sdist(self) -> None:
        entries = [
            {"url": "https://x/numpy-2.4.6-cp311-cp311-macosx_10_9_x86_64.whl", "hash": "sha256:a"},
            {"url": "https://x/numpy-2.4.6-cp311-cp311-macosx_14_0_arm64.whl", "hash": "sha256:b"},
            {"url": "https://x/numpy-2.4.6.tar.gz", "hash": "sha256:c"},
        ]

        wheel = sbom.matching_artifact({"cp311-cp311-macosx_14_0_arm64"}, entries)
        source = sbom.matching_artifact({"py3-none-any"}, entries)

        self.assertEqual(wheel["hash"], "sha256:b")  # type: ignore[index]
        self.assertEqual(source["hash"], "sha256:c")  # type: ignore[index]
        self.assertIsNone(sbom.matching_artifact({"py3-none-any"}, entries[:2]))

    def test_reads_wheels_and_sdist_from_lock(self) -> None:
        lock = """
version = 1
[[package]]
name = "Example_Pkg"
version = "1.0"
sdist = { url = "https://x/example-1.0.tar.gz", hash = "sha256:s" }
wheels = [{ url = "https://x/example-1.0-py3-none-any.whl", hash = "sha256:w" }]
"""
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "uv.lock"
            path.write_text(lock, encoding="utf-8")

            entries = sbom._locked_wheels(path)[("example-pkg", "1.0")]

        self.assertEqual([entry["hash"] for entry in entries], ["sha256:w", "sha256:s"])


if __name__ == "__main__":
    unittest.main()

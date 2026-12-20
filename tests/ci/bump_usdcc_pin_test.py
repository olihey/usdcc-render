"""Unit tests for tools/ci/bump_usdcc_pin.py."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools/ci"))

import bump_usdcc_pin  # noqa: E402

SAMPLE_COMMIT_OLD = "841279b26d1b791bed8fa46caaf52da5b898afe3"
SAMPLE_COMMIT_NEW = "b72d9bc1234567890abcdef1234567890abcdef1"


class BumpUsdccPinTest(unittest.TestCase):
    def test_normalize_version_strips_leading_v(self) -> None:
        self.assertEqual(
            bump_usdcc_pin.normalize_version("v0.2.0", SAMPLE_COMMIT_NEW),
            "0.2.0",
        )
        self.assertEqual(
            bump_usdcc_pin.normalize_version("0.2.0-rc.1", SAMPLE_COMMIT_NEW),
            "0.2.0-rc.1",
        )
        self.assertEqual(
            bump_usdcc_pin.normalize_version("refs/tags/v1.3.4", SAMPLE_COMMIT_NEW),
            "1.3.4",
        )

    def test_normalize_version_falls_back_to_snapshot(self) -> None:
        self.assertEqual(
            bump_usdcc_pin.normalize_version("", SAMPLE_COMMIT_NEW, fallback_version="0.1.0"),
            "0.1.0 (b72d9bc)",
        )

    def test_read_cmake_version(self) -> None:
        version = bump_usdcc_pin.read_cmake_version(REPO / "CMakeLists.txt")
        self.assertRegex(version, r"^[0-9]+\.[0-9]+\.[0-9]+$")

    def test_branch_name_sanitizes_snapshot_and_tags(self) -> None:
        self.assertEqual(
            bump_usdcc_pin.branch_name("0.2.0", SAMPLE_COMMIT_NEW),
            "bump/usdcc-render-0.2.0",
        )
        self.assertEqual(
            bump_usdcc_pin.branch_name("0.1.0 (b72d9bc)", SAMPLE_COMMIT_NEW),
            "bump/usdcc-render-0.1.0-b72d9bc",
        )

    def test_invalid_commit_fails(self) -> None:
        with self.assertRaises(SystemExit):
            bump_usdcc_pin.validate_commit("not-a-sha")
        with self.assertRaises(SystemExit):
            bump_usdcc_pin.validate_commit("841279b")

    def test_update_pin_writes_and_is_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pin = Path(tmp) / "usdcc-render.json"
            original_text = (
                "{\n"
                '  "repository": "https://github.com/olihey/usdcc-render",\n'
                f'  "commit": "{SAMPLE_COMMIT_OLD}",\n'
                '  "version": "0.1.0 (841279b)",\n'
                '  "platforms": ["macos-arm64"]\n'
                "}\n"
            )
            pin.write_text(original_text, encoding="utf-8")

            first = bump_usdcc_pin.update_pin(pin, SAMPLE_COMMIT_NEW, "0.2.0")
            self.assertTrue(first["changed"])
            self.assertEqual(first["old_commit"], SAMPLE_COMMIT_OLD)
            self.assertEqual(first["old_version"], "0.1.0 (841279b)")
            self.assertEqual(first["branch"], "bump/usdcc-render-0.2.0")

            written_text = pin.read_text(encoding="utf-8")
            self.assertTrue(written_text.endswith("\n"))
            # Single-line arrays in the rest of the file stay untouched.
            self.assertIn('  "platforms": ["macos-arm64"]\n', written_text)
            written = json.loads(written_text)
            self.assertEqual(written["commit"], SAMPLE_COMMIT_NEW)
            self.assertEqual(written["version"], "0.2.0")
            self.assertEqual(written["platforms"], ["macos-arm64"])

            second = bump_usdcc_pin.update_pin(pin, SAMPLE_COMMIT_NEW, "0.2.0")
            self.assertFalse(second["changed"])

    def test_cli_github_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "github_output.txt"
            old_env = os.environ.get("GITHUB_OUTPUT")
            os.environ["GITHUB_OUTPUT"] = str(out)
            try:
                rc = bump_usdcc_pin.main(
                    [
                        "--commit",
                        SAMPLE_COMMIT_NEW,
                        "--tag",
                        "v0.2.0",
                        "--resolve-only",
                        "--github-output",
                    ]
                )
            finally:
                if old_env is None:
                    os.environ.pop("GITHUB_OUTPUT", None)
                else:
                    os.environ["GITHUB_OUTPUT"] = old_env

            self.assertEqual(rc, 0)
            lines = dict(line.split("=", 1) for line in out.read_text(encoding="utf-8").splitlines())
            self.assertEqual(lines["commit"], SAMPLE_COMMIT_NEW)
            self.assertEqual(lines["short_commit"], "b72d9bc")
            self.assertEqual(lines["version"], "0.2.0")
            self.assertEqual(lines["branch"], "bump/usdcc-render-0.2.0")

    def test_cli_explicit_version_updates_pin(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pin = Path(tmp) / "usdcc-render.json"
            pin.write_text(
                json.dumps(
                    {
                        "repository": "https://github.com/olihey/usdcc-render",
                        "commit": SAMPLE_COMMIT_OLD,
                        "version": "0.1.0 (841279b)",
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            rc = bump_usdcc_pin.main(
                [
                    "--pin",
                    str(pin),
                    "--commit",
                    SAMPLE_COMMIT_NEW,
                    "--version",
                    "0.3.0",
                ]
            )
            self.assertEqual(rc, 0)
            written = json.loads(pin.read_text(encoding="utf-8"))
            self.assertEqual(written["commit"], SAMPLE_COMMIT_NEW)
            self.assertEqual(written["version"], "0.3.0")


if __name__ == "__main__":
    unittest.main()

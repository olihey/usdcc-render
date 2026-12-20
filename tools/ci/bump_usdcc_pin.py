#!/usr/bin/env python3
"""Updates olihey/usdcc's deps/usd-plugins/usdcc-render.json pin for a release.

Standard library only (Python 3.9+). Used by .github/workflows/release.yml to:
  1. Resolve the pin version string and PR branch name for a release tag or commit
     (--resolve-only).
  2. Update "commit" and "version" in deps/usd-plugins/usdcc-render.json in place,
     reporting whether anything changed so duplicate PRs are skipped.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

SHA_RE = re.compile(r"^[0-9a-f]{40}$")
VERSION_TAG_RE = re.compile(r"^v?([0-9]+\.[0-9]+(?:\.[0-9]+)?(?:[-+][0-9A-Za-z.-]+)?)$")
CMAKE_VERSION_RE = re.compile(r"project\s*\(\s*usdcc_render\s+VERSION\s+([^\s\)]+)")


def fail(message: str) -> None:
    raise SystemExit(message)


def read_cmake_version(cmake_lists: Path) -> str:
    text = cmake_lists.read_text(encoding="utf-8")
    match = CMAKE_VERSION_RE.search(text)
    if not match:
        fail(f"Could not find project(usdcc_render VERSION ...) in {cmake_lists}")
    return match.group(1)


def validate_commit(commit: str) -> str:
    commit = commit.strip().lower()
    if not SHA_RE.match(commit):
        fail(f"Expected a 40-character hex commit SHA, got {commit!r}")
    return commit


def normalize_version(tag: str | None, commit: str, fallback_version: str = "0.1.0") -> str:
    """Turns a release tag like 'v0.2.0' or '0.2.0' into '0.2.0', or falls back to
    '<fallback_version> (<short_sha>)' when building an untagged commit."""
    commit = validate_commit(commit)
    tag = (tag or "").strip()
    if tag:
        if tag.startswith("refs/tags/"):
            tag = tag[len("refs/tags/") :]
        match = VERSION_TAG_RE.match(tag)
        if match:
            return match.group(1)
        return tag.lstrip("v") or tag
    return f"{fallback_version} ({commit[:7]})"


def branch_name(version: str, commit: str) -> str:
    """Produces a clean git branch name for the pin-bump PR in olihey/usdcc."""
    commit = validate_commit(commit)
    slug = re.sub(r"[^0-9A-Za-z._-]+", "-", version.strip()).strip("-.")
    if not slug:
        slug = commit[:7]
    return f"bump/usdcc-render-{slug}"


def _replace_top_level_string(text: str, key: str, new_value: str) -> str:
    """Replaces a top-level string field in JSON text without reformatting the rest of the file."""
    pattern = re.compile(
        rf'^([ \t]*"{re.escape(key)}"[ \t]*:[ \t]*)"(?:[^"\\]|\\.)*"',
        re.MULTILINE,
    )
    matches = list(pattern.finditer(text))
    if len(matches) != 1:
        fail(f"Expected exactly 1 top-level {key!r} field, found {len(matches)}")
    encoded = json.dumps(new_value)
    match = matches[0]
    return text[: match.start()] + match.group(1) + encoded + text[match.end() :]


def update_pin(pin_path: Path, commit: str, version: str) -> dict[str, object]:
    commit = validate_commit(commit)
    version = version.strip()
    if not version:
        fail("Version must not be empty")

    original_text = pin_path.read_text(encoding="utf-8")
    data = json.loads(original_text)
    old_commit = data.get("commit", "")
    old_version = data.get("version", "")
    changed = old_commit != commit or old_version != version

    if changed:
        updated_text = _replace_top_level_string(original_text, "commit", commit)
        updated_text = _replace_top_level_string(updated_text, "version", version)
        verified = json.loads(updated_text)
        if verified.get("commit") != commit or verified.get("version") != version:
            fail("Updated pin JSON did not verify as expected")
        pin_path.write_text(updated_text, encoding="utf-8")

    return {
        "changed": changed,
        "old_commit": old_commit,
        "old_version": old_version,
        "commit": commit,
        "version": version,
        "branch": branch_name(version, commit),
    }


def write_github_output(values: dict[str, object]) -> None:
    output_path = os.environ.get("GITHUB_OUTPUT")
    if not output_path:
        return
    with open(output_path, "a", encoding="utf-8") as stream:
        for key, value in values.items():
            if isinstance(value, bool):
                rendered = "true" if value else "false"
            else:
                rendered = str(value)
            if "\n" in rendered:
                fail(f"Refusing to write multiline GitHub output for {key!r}")
            stream.write(f"{key}={rendered}\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--commit", required=True, help="Full 40-character git commit SHA")
    parser.add_argument("--tag", default="", help="Release tag (e.g. v0.2.0 or 0.2.0)")
    parser.add_argument(
        "--version",
        default="",
        help="Explicit pin version string (overrides --tag and --cmake-lists)",
    )
    parser.add_argument(
        "--cmake-lists",
        type=Path,
        help="CMakeLists.txt to read fallback project VERSION from when --tag is empty",
    )
    parser.add_argument(
        "--pin",
        type=Path,
        help="Path to usdcc's deps/usd-plugins/usdcc-render.json to update in place",
    )
    parser.add_argument(
        "--resolve-only",
        action="store_true",
        help="Only compute commit, version, and branch without editing any pin file",
    )
    parser.add_argument(
        "--github-output",
        action="store_true",
        help="Also append outputs to $GITHUB_OUTPUT",
    )
    args = parser.parse_args(argv)

    commit = validate_commit(args.commit)
    if args.version.strip():
        version = args.version.strip()
    else:
        fallback = read_cmake_version(args.cmake_lists) if args.cmake_lists else "0.1.0"
        version = normalize_version(args.tag, commit, fallback_version=fallback)

    if args.resolve_only:
        result: dict[str, object] = {
            "commit": commit,
            "short_commit": commit[:7],
            "version": version,
            "branch": branch_name(version, commit),
        }
    else:
        if not args.pin:
            fail("Pass --pin <path> or --resolve-only")
        result = update_pin(args.pin, commit, version)

    print(json.dumps(result, indent=2))
    if args.github_output:
        write_github_output(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

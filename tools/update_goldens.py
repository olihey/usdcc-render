"""Renders the golden images in tests/golden again, with the CPU backend of a build.

Usage: python3 tools/update_goldens.py BUILD_DIR

The goldens tie the CPU of one platform to the CPU of the others (docs/PARITY.md): render them
again only when the CPU's images are meant to change, with the build the others are held to
(Windows, MSVC, at present), and commit them with the change that moved them. Runs golden_test
with UCR_WRITE_GOLDENS=1, which writes the CPU's images in place of comparing them, then once more
to check them.
"""

import os
import subprocess
import sys


def ctest(build, env):
    return subprocess.run(["ctest", "--test-dir", build, "-R", "^golden_test$", "--output-on-failure"], env=env).returncode


def main():
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    build = os.path.abspath(sys.argv[1])
    if ctest(build, dict(os.environ, UCR_WRITE_GOLDENS="1")) != 0:
        print("writing the goldens failed")
        return 1
    if ctest(build, dict(os.environ, UCR_WRITE_GOLDENS="0")) != 0:
        print("the goldens just written do not compare equal")
        return 1
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    subprocess.run(["git", "-C", root, "status", "--short", "tests/golden"])
    return 0


if __name__ == "__main__":
    sys.exit(main())

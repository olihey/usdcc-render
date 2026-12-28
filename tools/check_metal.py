"""Runs the Metal tests on a Mac with Metal 4, and fails unless Metal rendered them.

Usage: python3 tools/check_metal.py [--build DIR] [--usd DIR] [--tests REGEX] [--exclude REGEX]
                                    [--no-build] [--no-source]

For a change that can touch Metal, before it merges: no machine of CI has Metal 4, so nothing there
renders with it. Run it with no other work on the GPU, as some tests measure time.

It configures DIR (default: build) if that is not done yet, builds it and runs the tests with the label
metal, on Metal alone. A test that fails, is skipped, or renders without saying that it did so with
Metal 4 makes this fail, and so does a run without any test.

Kernels compiled at build time are not what the packages have: they compile the source embedded in the
library when they start (UCR_METAL_KERNELS=SOURCE). So metal_parity_test runs again in such a build, in
DIR-source, set up as DIR is.

  --build DIR      the build folder
  --usd DIR        the OpenUSD install to configure a new build with (UCR_PXR_ROOT)
  --tests REGEX    only the tests whose names match
  --exclude REGEX  not the tests whose names match
  --no-build       use DIR as it is, and leave out DIR-source
  --no-source      leave out DIR-source

Exits with 0 when every test passed on Metal, 1 when not, and 2 where they cannot run.
"""

import argparse
import json
import os
import platform
import re
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# What the plugin says when Metal renders (MetalDevice::description).
RENDERED = "usdcc Render: Metal 4, "
# What DIR-source has from DIR beside the options of this project.
SHARED_OPTIONS = r"CMAKE_(BUILD_TYPE|PREFIX_PATH|MAKE_PROGRAM|(C|CXX|OBJCXX)_COMPILER|OSX_\w+)|Python3_\w+|\w+_(DIR|ROOT)"


class Problem(Exception):
    """Something that keeps the tests from running."""


def run(command):
    print("$ " + " ".join(command), flush=True)
    if subprocess.run(command).returncode != 0:
        raise Problem(f"{command[0]} failed")


def cache_of(build):
    """The options a build folder was configured with: {name: (type, value)}, none if it was not."""
    path = os.path.join(build, "CMakeCache.txt")
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as f:
        entries = re.findall(r"^([^#/\s][^:=\n]*):(\w+)=(.*)$", f.read(), re.M)
    return {name: (kind, value) for name, kind, value in entries}


def configure(build, usd):
    command = ["cmake", "-S", ROOT, "-B", build]
    if not cache_of(build):
        command += ["-G", "Ninja", "-DCMAKE_BUILD_TYPE=RelWithDebInfo"]
        if usd:
            command.append(f"-DUCR_PXR_ROOT={os.path.abspath(os.path.expanduser(usd))}")
    run(command + ["-DUCR_ENABLE_METAL=ON", "-DBUILD_TESTING=ON"])


def configure_source(build, source):
    cache = cache_of(build)
    options = [f"-D{name}:{kind}={value}" for name, (kind, value) in cache.items()
               if kind not in ("INTERNAL", "STATIC") and value and not value.endswith("-NOTFOUND")
               and name != "UCR_METAL_KERNELS" and (name.startswith("UCR_") or re.fullmatch(SHARED_OPTIONS, name))]
    run(["cmake", "-S", ROOT, "-B", source, "-G", cache["CMAKE_GENERATOR"][1], *options,
         "-DUCR_METAL_KERNELS=SOURCE"])


def tests_of(build, tests, exclude):
    """The tests with the label metal: {name: whether it renders with the plugin}."""
    listing = subprocess.run(["ctest", "--test-dir", build, "--show-only=json-v1", "-L", "^metal$"],
                             capture_output=True, text=True)
    if listing.returncode != 0:
        raise Problem(f"ctest cannot list the tests of {build}: {listing.stderr.strip()}")
    found = {}
    for test in json.loads(listing.stdout)["tests"]:
        name = test["name"]
        if (tests and not re.search(tests, name)) or (exclude and re.search(exclude, name)):
            continue
        # ucr_test_env (tests/CMakeLists.txt) names the plugin to each test that loads it.
        environment = [p["value"] for p in test.get("properties", []) if p["name"] == "ENVIRONMENT"]
        found[name] = any(e.startswith("PXR_PLUGINPATH_NAME=") for values in environment for e in values)
    return found


def check(build, tests, exclude):
    """Runs the tests of a build and gives back a line for each that did not pass on Metal."""
    wanted = tests_of(build, tests, exclude)
    if not wanted:
        raise Problem(f"{build} has no such test with the label metal")
    print(f"\n{len(wanted)} tests on Metal in {build}", flush=True)
    results = os.path.join(build, "check_metal.xml")
    if os.path.exists(results):
        os.remove(results)
    # The whole output of the tests that pass too, as it says what rendered.
    subprocess.run(["ctest", "--test-dir", build, "--output-on-failure", "--timeout", "1200",
                    "-R", "^(" + "|".join(map(re.escape, wanted)) + ")$", "--output-junit", results,
                    "--test-output-size-passed", "10000000", "--test-output-size-failed", "10000000"],
                   env={**os.environ, "UCR_BACKEND": "metal"})
    if not os.path.exists(results):
        raise Problem("ctest wrote no results")
    ran = {case.get("name"): case for case in ET.parse(results).getroot().iter("testcase")}
    problems = []
    for name, renders in wanted.items():
        case = ran.get(name)
        said = (case.findtext("system-out") or "") if case is not None else ""
        why = re.search(r"Metal backend unavailable[^\n]*", said)
        if case is None:
            problems.append(f"{name}: did not run")
        elif case.get("status") != "run":
            how = "failed" if case.get("status") == "fail" else "was skipped"
            problems.append(f"{name}: {how}" + (f" ({why.group(0)})" if why else ""))
        elif renders and RENDERED not in said:
            problems.append(f"{name}: passed, but does not say that Metal rendered")
    return len(wanted), problems


def main():
    summary, usage, details = __doc__.split("\n\n", 2)
    parser = argparse.ArgumentParser(usage=usage.removeprefix("Usage: "), description=summary + "\n\n" + details,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--build", default=os.path.join(ROOT, "build"), help=argparse.SUPPRESS)
    parser.add_argument("--usd", default=os.environ.get("UCR_PXR_ROOT"), help=argparse.SUPPRESS)
    parser.add_argument("--tests", help=argparse.SUPPRESS)
    parser.add_argument("--exclude", help=argparse.SUPPRESS)
    parser.add_argument("--no-build", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--no-source", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise Problem("this needs a Mac with Apple silicon")

    start = time.time()
    build = os.path.abspath(args.build)
    if not args.no_build:
        configure(build, args.usd)
        run(["cmake", "--build", build, "--parallel"])
    elif not cache_of(build):
        raise Problem(f"{build} is not a build folder")
    count, problems = check(build, args.tests, args.exclude)

    if not (args.no_build or args.no_source) and cache_of(build)["UCR_METAL_KERNELS"][1] != "SOURCE":
        source = build + "-source"
        configure_source(build, source)
        run(["cmake", "--build", source, "--parallel", "--target", "parity_test"])
        more, others = check(source, "^metal_parity_test$", None)
        count += more
        problems += [f"kernels compiled at start-up: {problem}" for problem in others]

    print(f"\n{count - len(problems)} of {count} tests passed on Metal, {(time.time() - start) / 60:.0f} minutes")
    for problem in problems:
        print("  " + problem)
    return 1 if problems else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Problem as problem:
        print(f"check_metal: {problem}", file=sys.stderr)
        sys.exit(2)

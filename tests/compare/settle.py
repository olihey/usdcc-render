#!/usr/bin/env python3
"""How fast the viewport's image gets good once the camera stops: error against the converged image over
time, for each stage, as `interactive_test --settle` prints it. This is what the phases of
docs/CONVERGENCE_PLAN.md are judged by.

  settle.py --build build-26.11 [--against other/plugin/usd] [--references dir] \\
      tests/scenes/m3_lights.usda "tests/scenes/denoise_hard.usda --lens --time 1" ...

Words after a stage's path are options of interactive_test for that stage. --against measures another build's
plugin directory too; --references keeps the converged images, which take minutes, for the next run. Run it
with nothing else on the machine. The environment has to find OpenUSD (DYLD_LIBRARY_PATH) and Open Image Denoise
(UCR_OIDN_LIBRARY).
"""
import argparse
import os
import pathlib
import re
import shlex
import subprocess

TIMES = (0.15, 0.4, 0.8, 1.6, 3.2)


def settle(build, plugin, denoise, stage, options, args):
    command = [f"{build}/tests/interactive_test", stage, "--size", args.size, "--settle", "20"]
    for setting in ("frameBudgetMs=33", "maxSamples=256", "noiseThreshold=0.01", f"viewportDenoise={denoise}"):
        command += ["--set", setting]
    if args.references:
        command += ["--references", os.path.join(args.references, pathlib.Path(stage).stem + "_")]
    out = subprocess.run(command + options, capture_output=True, text=True,
                         env=dict(os.environ, PXR_PLUGINPATH_NAME=str(plugin)))
    points = [(float(ms) * 1e-3, float(error))
              for ms, error in re.findall(r"(\d+) ms  error ([\d.]+) e-4", out.stdout)]
    if out.returncode != 0 or not points:
        raise SystemExit(f"{stage}: {out.stdout[-500:]}{out.stderr[-500:]}")
    return points


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--build", required=True)
    parser.add_argument("--against", help="plugin directory of another build")
    parser.add_argument("--references")
    parser.add_argument("--size", default="1280x934")
    parser.add_argument("stages", nargs="+")
    args = parser.parse_args()
    if args.references:
        os.makedirs(args.references, exist_ok=True)

    plugin = pathlib.Path(args.build).resolve() / "plugin" / "usd"
    builds = [("raw", plugin, 0), ("denoised", plugin, 1)]
    if args.against:
        builds.insert(0, ("against", pathlib.Path(args.against).resolve(), 0))
    print("Mean squared error after a tone curve, x 1e-4, of the image shown at a time\n")
    print("| Stage | |" + "".join(f" {t:g} s |" for t in TIMES) + " Finished |")
    print("|---|---|" + "---|" * (len(TIMES) + 1))
    for words in args.stages:
        stage, *options = shlex.split(words)
        for name, where, denoise in builds:
            points = settle(args.build, where, denoise, stage, options, args)
            # The nearest of the images read, which are about at these times.
            shown = [min(points, key=lambda p: abs(p[0] - t)) if t < points[-1][0] else None for t in TIMES]
            cells = "".join(f" {p[1]:.3f} |" if p else " |" for p in shown)
            print(f"| {pathlib.Path(stage).stem} | {name} |{cells} {points[-1][1]:.3f} in {points[-1][0]:.1f} s |",
                  flush=True)


if __name__ == "__main__":
    main()

"""Times a build on the benchmark stages and sets the numbers against the baseline.

Usage: python3 tools/bench/bench.py BUILD_DIR [options]

  --backend NAME          optix, metal or cpu (default: the one the delegate picks)
  --stages A,B            some of the stages (default: all)
  --runs N                timed runs of a stage; the fastest counts (default 3)
  --samples N             samples of a timed run at least; a run that is over too soon for a
                          rate is made again with more (default 256, on the cpu 24)
  --resolution WxH        pixels (default 1280x720)
  --noise                 noise per sample too, against a reference render (slow)
  --reference-samples N   samples of that reference (default 2048)
  --baseline FILE         what to compare with (default tools/bench/baseline.json)
  --write-baseline        put this run's numbers into the baseline file
  --out DIR               stages, images and results.json (default BUILD_DIR/bench)

Renders each stage with BUILD_DIR/bin/ucr_bench: through Hydra, as a final frame, with adaptive
sampling and the denoisers off, 8 bounces. For each stage (docs/PERFORMANCE_PLAN.md, phase 0):

  ms/sample    seconds between the first quarter of the samples and the last, by the samples between
  first s      seconds from the first Render() to the first sample, the fastest of the runs
  bounce ms    ms/sample with two bounces less ms/sample with one: what a hit costs
  noise        with --noise: relative squared error x samples, of 64-sample renders against the reference
  noise x ms   the two multiplied: the time for a given noise, which is what a change must not make worse

On OptiX it also runs kernel_check.py on the build's kernel. The stages are those of tests/scenes
and, where the OpenUSD install has MaterialX's chess set, four made of it (chess_stages.py).
Nothing else should use the GPU or the processor while this runs. Exits with 1 when a run failed.
"""

import json
import os
import platform
import re
import shutil
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import chess_stages  # noqa: E402
import kernel_check  # noqa: E402

REPO_STAGES = ["m1_features", "m2_materials", "m2_patterns", "m3_lights", "guiding_room", "dispersion", "denoise_hard"]
SHORT_SAMPLES = 64  # of the renders whose noise is measured


def cache(build):
    """The build's CMake cache as {name: value}."""
    entries = {}
    with open(os.path.join(build, "CMakeCache.txt"), encoding="utf-8", errors="replace") as source:
        for line in source:
            found = re.match(r"([A-Za-z_][\w-]*):[A-Z]+=(.*)", line.strip())
            if found:
                entries[found.group(1)] = found.group(2)
    return entries


def environment(build, entries):
    """What ctest gives the tests: the build's plugin, and OpenUSD's libraries (and CUDA's) to load."""
    env = dict(os.environ)
    env.setdefault("PXR_PLUGINPATH_NAME", os.path.join(build, "plugin", "usd"))
    # The film's kernels for the scene's features from the first sample on, not the ones for every
    # scene while those compile: one kind of kernel for a timing.
    env.setdefault("UCR_OPTIX_SPECIALISE", "wait")
    usd = entries.get("UCR_PXR_ROOT", "")
    if platform.system() == "Windows":
        paths = [os.path.join(usd, "bin"), os.path.join(usd, "lib"), entries.get("CUDAToolkit_BIN_DIR", "")]
        env["PATH"] = os.pathsep.join([p for p in paths if p] + [env.get("PATH", "")])
    else:
        name = "DYLD_LIBRARY_PATH" if platform.system() == "Darwin" else "LD_LIBRARY_PATH"
        env[name] = os.pathsep.join([os.path.join(usd, "lib")] + ([env[name]] if env.get(name) else []))
    return env


class GpuWatch:
    """The GPU's utilisation while a render runs, where nvidia-smi can say it."""

    def __init__(self, wanted):
        self.values = []
        self.process = None
        if wanted and shutil.which("nvidia-smi"):
            self.process = subprocess.Popen(
                ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits", "-lms", "250"],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
            threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.process.stdout:
            try:
                self.values.append(float(line))
            except ValueError:
                pass

    def stop(self):
        """The mean of the busier half of the readings: start-up and shutdown are not the render."""
        if not self.process:
            return None
        self.process.terminate()
        self.process.wait()
        busy = sorted(self.values)[len(self.values) // 2:]
        return sum(busy) / len(busy) if busy else None


class Bench:
    def __init__(self, build, backend, resolution, out):
        self.build = build
        self.backend = backend
        self.resolution = resolution
        self.out = out
        entries = cache(build)
        self.usd_root = entries.get("UCR_PXR_ROOT", "")
        self.env = environment(build, entries)
        self.program = os.path.join(build, "bin", "ucr_bench" + (".exe" if platform.system() == "Windows" else ""))

    def render(self, stage, camera, samples, settings=(), image=None, watch=False):
        """One run of ucr_bench: its JSON, with rate_ms and gpu_util added, or {"error": ...}."""
        args = [self.program, stage, "--camera", camera, "--resolution", self.resolution]
        chosen = {"maxSamples": samples, "noiseThreshold": 0, "viewportDenoise": "false", "denoise": "off",
                  "maxBounces": 8, "frameBudgetMs": 200}
        if self.backend:
            chosen["backend"] = self.backend
        chosen.update(dict(settings))
        for name, value in chosen.items():
            args += ["--set", f"{name}={value}"]
        if image:
            args += ["--output", image]
        gpu = GpuWatch(watch and self.backend != "cpu")
        done = subprocess.run(args, env=self.env, capture_output=True, text=True)
        util = gpu.stop()
        line = next((l for l in done.stdout.splitlines() if l.startswith("{")), None)
        if done.returncode != 0 or not line:
            return {"error": (done.stderr or done.stdout or f"exit {done.returncode}").strip()[-400:]}
        result = json.loads(line)
        result["rate_ms"], result["span_s"] = rate(result["timeline"])
        result["gpu_util"] = util
        result["samples"] = samples
        return result

    def timed(self, stage, camera, samples, settings=(), watch=False):
        """A run long enough for a rate: with more samples until those that count take three seconds."""
        while True:
            run = self.render(stage, camera, samples, settings, watch=watch)
            if "error" in run or samples >= 65536 or (run["rate_ms"] and run["span_s"] >= 3.0):
                return run
            samples = min(65536, int(samples * max(2.0, 4.0 / max(run["span_s"], 0.05))))

    def compare(self, image, reference):
        done = subprocess.run([self.program, "--compare", image, reference], env=self.env, capture_output=True, text=True)
        return json.loads(done.stdout)["relmse"] if done.returncode == 0 else None


def rate(timeline, skip=0.25):
    """ms per sample after the first quarter of the samples (start-up is not the rate), and the
    seconds that is measured over. No rate from fewer than three points of the timeline."""
    if not timeline:
        return None, 0.0
    last_time, last_count = timeline[-1]
    first_time, first_count = next(point for point in timeline if point[1] >= max(timeline[0][1], last_count * skip))
    if len(timeline) < 3 or last_count == first_count:
        return None, last_time - first_time
    return 1000.0 * (last_time - first_time) / (last_count - first_count), last_time - first_time


def measure(bench, name, stage, camera, options):
    """A stage's numbers as a dict; "error" in it when a run failed."""
    row = {}
    runs = [bench.timed(stage, camera, options["samples"], watch=True)]
    if "error" not in runs[0]:
        runs += [bench.render(stage, camera, runs[0]["samples"], watch=True) for _ in range(options["runs"] - 1)]
    failed = next((run for run in runs if "error" in run or not run["rate_ms"]), None)
    if failed:
        return {"error": failed.get("error", "too few samples for a rate")}
    row["samples"] = runs[0]["samples"]
    row["backend"] = runs[0]["stats"].get("backend", bench.backend)
    row["ms_per_sample"] = min(run["rate_ms"] for run in runs)
    row["spread"] = max(run["rate_ms"] for run in runs) / row["ms_per_sample"] - 1.0
    row["first_sample_s"] = min(run["timeline"][0][0] for run in runs)
    utils = [run["gpu_util"] for run in runs if run["gpu_util"] is not None]
    if utils:
        row["gpu_util"] = max(utils)

    bounces = [bench.timed(stage, camera, row["samples"], settings={"maxBounces": depth}) for depth in (1, 2)]
    if all("error" not in run and run["rate_ms"] for run in bounces):
        row["bounce_ms"] = bounces[1]["rate_ms"] - bounces[0]["rate_ms"]

    if options["noise"]:
        many = options["reference_samples"]
        reference = os.path.join(bench.out, f"{name}_reference.bin")
        errors = []
        if "error" not in bench.render(stage, camera, many, settings={"seed": 1000}, image=reference):
            for seed in (1, 2):
                image = os.path.join(bench.out, f"{name}_seed{seed}.bin")
                if "error" not in bench.render(stage, camera, SHORT_SAMPLES, settings={"seed": seed}, image=image):
                    errors.append(bench.compare(image, reference))
        if len(errors) == 2 and None not in errors:
            # The reference has noise of its own, 64/N of the short render's: taken out.
            row["noise"] = sum(errors) / 2 * SHORT_SAMPLES / (1.0 + SHORT_SAMPLES / many)
            row["noise_x_ms"] = row["noise"] * row["ms_per_sample"]
        else:
            row["error"] = "the noise renders failed"
    return row


def cell(value, form):
    return format(value, form) if value is not None else "-"


def main():
    args = sys.argv[1:]
    values = {"--backend": "", "--stages": "", "--runs": "3", "--samples": "", "--resolution": "1280x720",
              "--reference-samples": "2048", "--baseline": os.path.join(HERE, "baseline.json"), "--out": ""}
    flags = {"--noise": False, "--write-baseline": False}
    positional = []
    i = 0
    while i < len(args):
        if args[i] in values and i + 1 < len(args):
            values[args[i]] = args[i + 1]
            i += 2
        elif args[i] in flags:
            flags[args[i]] = True
            i += 1
        elif args[i].startswith("-"):
            print(__doc__)
            return 2
        else:
            positional.append(args[i])
            i += 1
    if len(positional) != 1:
        print(__doc__)
        return 2
    build = os.path.abspath(positional[0])
    out = os.path.abspath(values["--out"] or os.path.join(build, "bench"))
    os.makedirs(out, exist_ok=True)
    bench = Bench(build, values["--backend"], values["--resolution"], out)
    if not os.path.exists(bench.program):
        print(f"{bench.program} is not built (UCR_BUILD_BENCH)")
        return 2
    options = {"runs": int(values["--runs"]), "noise": flags["--noise"],
               "samples": int(values["--samples"] or (24 if bench.backend == "cpu" else 256)),
               "reference_samples": int(values["--reference-samples"])}

    scenes = os.path.join(os.path.dirname(os.path.dirname(HERE)), "tests", "scenes")
    stages = {name: (os.path.join(scenes, name + ".usda"), "/World/Camera") for name in REPO_STAGES}
    chess = chess_stages.write(bench.usd_root, os.path.join(out, "stages"))
    if not chess:
        print(f"no chess stages: {bench.usd_root} has no MaterialX chess set")
    stages.update(chess)
    if values["--stages"]:
        unknown = [name for name in values["--stages"].split(",") if name not in stages]
        if unknown:
            print("no stage " + ", ".join(unknown) + "; there are " + ", ".join(stages))
            return 2
        stages = {name: stages[name] for name in values["--stages"].split(",")}

    baseline = {}
    if os.path.exists(values["--baseline"]):
        with open(values["--baseline"], encoding="utf-8") as source:
            baseline = json.load(source)

    results = {"resolution": values["--resolution"], "samples": options["samples"], "stages": {}}
    print(f"{'stage':<20} {'ms/sample':>10} {'baseline':>9} {'faster':>7} {'first s':>8} {'bounce ms':>10} "
          f"{'noise':>7} {'noise x ms':>11} {'gpu %':>6}")
    failed = False
    backend = bench.backend
    for name, (stage, camera) in stages.items():
        row = measure(bench, name, stage, camera, options)
        results["stages"][name] = row
        if "ms_per_sample" not in row:
            print(f"{name:<20} failed: {row['error']}")
            failed = True
            continue
        failed = failed or "error" in row
        backend = row["backend"]
        before = baseline.get(backend, {}).get("stages", {}).get(name, {}).get("ms_per_sample")
        same = baseline.get(backend, {}).get("resolution") == values["--resolution"]
        before = before if same else None
        print(f"{name:<20} {row['ms_per_sample']:>10.2f} {cell(before, '>9.2f'):>9} "
              f"{cell(before / row['ms_per_sample'] if before else None, '.2f'):>6}x {row['first_sample_s']:>8.2f} "
              f"{cell(row.get('bounce_ms'), '.2f'):>10} {cell(row.get('noise'), '.3f'):>7} "
              f"{cell(row.get('noise_x_ms'), '.2f'):>11} {cell(row.get('gpu_util'), '.0f'):>6}", flush=True)
    results["backend"] = backend

    ptx = os.path.join(build, "plugin", "usd", "hdUcr", "resources", "ucr_kernels.ptx")
    if backend == "optix" and os.path.exists(ptx):
        results["kernel"] = kernel_check.summary(ptx)
        kernel = results["kernel"]
        print(f"kernel: {kernel['functions']} functions, {kernel['calls']} calls between them, "
              f"largest frame {kernel['largest_frame']} bytes")

    with open(os.path.join(out, "results.json"), "w", encoding="utf-8") as target:
        json.dump(results, target, indent=1)
    if flags["--write-baseline"] and not failed:
        commit = subprocess.run(["git", "-C", HERE, "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
        kept = baseline.get(backend, {}) if baseline.get(backend, {}).get("resolution") == values["--resolution"] else {}
        entry = {"date": time.strftime("%Y-%m-%d"), "commit": commit.stdout.strip(), "machine": kept.get("machine", ""),
                 "resolution": values["--resolution"], "stages": dict(kept.get("stages", {}))}
        for name, row in results["stages"].items():
            # A run without --noise keeps the noise the baseline had.
            merged = dict(entry["stages"].get(name, {}))
            merged.update({key: round(value, 4) for key, value in row.items() if key not in ("backend", "spread", "gpu_util", "samples")})
            entry["stages"][name] = merged
        if "kernel" in results:
            entry["kernel"] = results["kernel"]
        baseline[backend] = entry
        with open(values["--baseline"], "w", encoding="utf-8", newline="\n") as target:
            json.dump(baseline, target, indent=1)
            target.write("\n")
        print("baseline written to " + values["--baseline"])
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

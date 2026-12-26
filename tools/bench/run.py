#!/usr/bin/env python3
"""Runs the benchmark suite of usdcc Render and says where the time goes (docs/BENCHMARKS.md).

    python3 tools/bench/run.py                       every scene, as the renderer is, 5 times
    python3 tools/bench/run.py --set attribution     with each part of the path tracer left out in turn
    python3 tools/bench/run.py --set workload        counts of rays, shading and path lengths (CPU backend)
    python3 tools/bench/run.py --compare before.json against an earlier result

Options:
    --ucr PATH          the renderer (default build/bin/ucr)
    --scenes a,b        only these scenes; --tier micro|lookdev|production for a tier
    --set NAME          a set of configurations of suite.json (default baseline)
    --configs a,b       configurations by name, in place of a set
    --repeats N         processes for each scene and configuration (default 5; 1 for --set workload)
    --samples N         samples for every scene, in place of the suite's
    --resolution WxH    in place of the suite's
    --scale S           size of the generated scenes; 0.1 for a quick check of the tools
    --assets DIR        where the assets not in the repository are (default $UCR_BENCH_ASSETS, else ~/deps/scenes)
    --work DIR          where scenes are made and results go (default build/bench)
    --label NAME        the result's name (default the time)
    --compare FILE      a result to compare with
    --wait-idle MINUTES how long to wait, before any run, for other work on the machine to end (default 10).
                        Still busy after that, the suite stops and keeps what it has
    --resume            goes on with the result of this --label that was stopped, running what it lacks
    --force             runs on a busy machine all the same, and marks the runs
    --pause SECONDS     rest between runs, beyond the second the look at the machine takes (default 0)
    --list              the scenes and configurations, without running

Standard library only. Every run is a process of its own; runs of the configurations and scenes
are interleaved over the repeats, so that drift of the machine does not favour one of them. No run
starts while something else uses the CPU or the GPU or the screen is being redrawn, and the result is
saved after every run. Runs that were disturbed, or are slower than the best run of their kind, are
left out of the figures; what then has no two runs that agree is run again.
"""

import json
import math
import os
import platform
import random
import re
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))
import make_scenes  # noqa: E402

NOISE = ("Coding Error", "Referenced from", "Reason:", "AcquireDevice")
# Other work on the machine, looked at for a second between runs, when nothing of the suite's runs:
# percent of all cores in use, and of the GPU. An idle Mac with its applications open stays under both.
BUSY_CPU = 15.0
BUSY_GPU = 10.0
BUSY_LOAD = 4.0  # where neither can be read: the one minute load average
# The window server's share of one core. Each time the screen is redrawn the compositor takes the GPU
# for about a millisecond, which a sample then waits for: a progress animation alone costs 3%, a
# window being worked in 10% and more, and neither shows in the two figures above.
BUSY_SCREEN = 5.0
# A run counts as slowed when it is this much above the best run of its scene and configuration:
# nothing but a disturbance makes one run of the same pipeline slower than another.
SLOW = (1.015, 0.05)  # times the best, plus milliseconds
EXTRA_ROUNDS = 3  # more runs for what has no two runs that agree


# ---------------------------------------------------------------------------------------------
# The machine


def sh(*command):
    try:
        return subprocess.run(command, capture_output=True, text=True, timeout=20).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def machine():
    info = {"platform": platform.platform(), "python": platform.python_version()}
    if sys.platform == "darwin":
        info["model"] = sh("sysctl", "-n", "hw.model")
        info["chip"] = sh("sysctl", "-n", "machdep.cpu.brand_string")
        info["cores"] = sh("sysctl", "-n", "hw.ncpu")
        info["memoryGB"] = round(int(sh("sysctl", "-n", "hw.memsize") or 0) / 2**30)
        info["os"] = sh("sw_vers", "-productVersion") + " " + sh("sw_vers", "-buildVersion")
    info["commit"] = sh("git", "-C", str(ROOT), "rev-parse", "HEAD")
    info["dirty"] = bool(sh("git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no"))
    return info


def power_state():
    """What can make a run slow for reasons that are not the renderer's."""
    state = {}
    try:
        # Other work on the machine: with every core idle this is well under 1.
        state["load"] = round(os.getloadavg()[0], 2)
    except (AttributeError, OSError):
        pass
    if sys.platform != "darwin":
        return state
    battery = sh("pmset", "-g", "batt")
    state["onBattery"] = "Battery Power" in battery
    settings = sh("pmset", "-g")
    for line in settings.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0] in ("lowpowermode", "powermode"):
            state[parts[0]] = parts[1]
    therm = sh("pmset", "-g", "therm")
    for line in therm.splitlines():
        if "CPU_Speed_Limit" in line:
            state["cpuSpeedLimit"] = int(line.split("=")[-1].strip() or 100)
    state["thermalWarning"] = "No thermal warning level has been recorded" not in therm
    return state


_compositor = []


def compositor_seconds():
    """CPU time the window server has used so far, None where there is none to ask."""
    if sys.platform != "darwin":
        return None
    if not _compositor:
        _compositor.append((sh("pgrep", "-x", "WindowServer").split() or [""])[0])
    if not _compositor[0]:
        return None
    try:
        parts = [float(v) for v in sh("ps", "-o", "cputime=", "-p", _compositor[0]).split(":")]
    except ValueError:
        return None
    return sum(v * 60**i for i, v in enumerate(reversed(parts))) if parts else None


def screen_share(before, seconds):
    """Percent of a core the window server used since `before`, over `seconds`."""
    after = compositor_seconds()
    if before is None or after is None or seconds <= 0:
        return 0.0
    return 100.0 * (after - before) / seconds


def others():
    """What else is using the machine right now; empty when it is free."""
    out = []
    if sys.platform == "darwin":
        start, drawn = time.monotonic(), compositor_seconds()
        usage = [line for line in sh("top", "-l", "2", "-n", "0", "-s", "1").splitlines() if line.startswith("CPU usage")]
        share = screen_share(drawn, time.monotonic() - start)
        idle = re.search(r"([\d.]+)% idle", usage[-1]) if usage else None
        if idle and 100.0 - float(idle.group(1)) > BUSY_CPU:
            out.append("CPU %.0f%% in use" % (100.0 - float(idle.group(1))))
        gpu = re.search(r'"Device Utilization %"=(\d+)', sh("ioreg", "-r", "-d", "1", "-w", "0", "-c", "IOAccelerator"))
        if gpu and int(gpu.group(1)) > BUSY_GPU:
            out.append("GPU %s%% in use" % gpu.group(1))
        if share > BUSY_SCREEN:
            out.append("screen being redrawn (window server at %.0f%% of a core)" % share)
        return out
    try:
        if os.getloadavg()[0] > BUSY_LOAD:
            out.append("load %.1f" % os.getloadavg()[0])
    except (AttributeError, OSError):
        pass
    return out


def wait_free(minutes, force):
    """Waits for the machine to be free. What still uses it when forced; None when the wait ran out."""
    start = time.monotonic()
    deadline = start + 60.0 * minutes
    said = False
    while True:
        why = others()
        if not why or force:
            return why
        if time.monotonic() >= deadline:
            return None
        # The GPU's figure is an average over the last seconds, so right after a run it still
        # shows that run: look again soon, and only say so once it lasts.
        lasting = time.monotonic() - start > 20.0
        if lasting and not said:
            print("waiting for the machine: %s" % ", ".join(why), flush=True)
            said = True
        time.sleep(15 if lasting else 2)


def complaints(state):
    out = []
    if state.get("onBattery"):
        out.append("on battery")
    if state.get("lowpowermode") == "1" or state.get("powermode") == "1":
        out.append("low power mode")
    if state.get("cpuSpeedLimit", 100) < 100:
        out.append("CPU speed limited to %d%%" % state["cpuSpeedLimit"])
    if state.get("thermalWarning"):
        out.append("thermal warning recorded")
    return out


# ---------------------------------------------------------------------------------------------
# Scenes


def prepare(scene, args, work):
    """The stage file of a scene, made if it has to be; None with the reason when it cannot be."""
    if "generated" in scene:
        folder = make_scenes.make(work / ("scenes_%g" % args.scale), [scene["generated"]], args.scale, log=lambda m: print("  " + m))
        return folder / (scene["generated"] + ".usda"), None
    if "template" in scene:
        asset = Path(args.assets) / scene["requires"]
        if not asset.exists():
            return None, "needs %s" % asset
        text = (HERE / "scenes" / (scene["template"] + ".usda.in")).read_text().replace("{asset}", str(asset))
        path = work / "scenes" / (scene["template"] + ".usda")
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists() or path.read_text() != text:
            path.write_text(text)
        return path, None
    path = ROOT / scene["stage"]
    return (path, None) if path.exists() else (None, "needs %s" % path)


# ---------------------------------------------------------------------------------------------
# One run


def median(values):
    return statistics.median(values) if values else 0.0


def percentile(values, p):
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(p * len(ordered)))]


def run(ucr, stage, scene, config, args, defaults):
    samples = args.samples or config.get("samples") or scene.get("samples") or defaults["samples"]
    warmup = min(config.get("warmup", defaults["warmup"]), max(0, samples - 2))
    width, height = (int(v) for v in (args.resolution or scene.get("resolution") or defaults["resolution"]).split("x"))
    scale = config.get("resolutionScale", 1.0)
    width, height = max(2, round(width * scale / 2) * 2), max(2, round(height * scale / 2) * 2)
    with tempfile.TemporaryDirectory(prefix="ucrbench") as temp:
        report = Path(temp) / "bench.json"
        command = [str(ucr), str(stage), "-c", scene["camera"], "-r", "%dx%d" % (width, height), "-n", str(samples)]
        command += ["-q", "--no-output", "--bench", str(report)]
        settings = dict(defaults.get("settings", {}))
        settings.update(scene.get("settings", {}))
        for name, value in settings.items():
            command += ["--set", "%s=%s" % (name, value)]
        if "refine" in scene:
            command += ["--refine", str(scene["refine"])]
        if "frame" in scene:
            command += ["-f", str(scene["frame"])]
        command += config.get("args", [])
        env = dict(os.environ)
        env.update(config.get("env", {}))
        start, drawn = time.monotonic(), compositor_seconds()
        done = subprocess.run(command, capture_output=True, text=True, env=env)
        seconds = time.monotonic() - start
        screen = screen_share(drawn, seconds)
        if done.returncode != 0 or not report.exists():
            lines = [l for l in (done.stderr + done.stdout).splitlines() if l.strip() and not any(n in l for n in NOISE)]
            return {"error": "exit %d: %s" % (done.returncode, " | ".join(lines[-3:])[:400]), "command": command}
        data = json.loads(report.read_text())
    render = data["renders"][0]
    bench = render.get("bench") or {}
    wall = bench.get("sampleWallMs") or bench.get("sampleCallMs") or []
    gpu = bench.get("sampleGpuMs") or []
    steady_wall, steady_gpu = wall[warmup:], gpu[warmup:]
    has_gpu = any(v > 0 for v in steady_gpu)
    # The time of a sample: the GPU's own where there is one, else the device's.
    steady = steady_gpu if has_gpu else steady_wall
    quarter = max(1, len(steady) // 4)
    out = {
        "msPerSample": median(steady),
        "minMsPerSample": min(steady) if steady else 0.0,
        "p95MsPerSample": percentile(steady, 0.95),
        "wallMsPerSample": median(steady_wall),
        "gpuMsPerSample": median(steady_gpu) if has_gpu else None,
        # The end of the run against its start: above 1 the machine slowed down while it ran.
        "drift": median(steady[-quarter:]) / median(steady[:quarter]) if steady and median(steady[:quarter]) > 0 else 1.0,
        "firstSampleMs": wall[0] if wall else 0.0,
        "samples": render["samples"],
        "pixels": render["pixels"],
        "resolution": render["resolution"],
        "backend": render["backend"],
        "pipelineExact": bench.get("pipelineExact", True),
        "pipelineVariant": bench.get("pipelineVariant", 0),
        # Paths whose deep bounces had a dispatch of their own; -1 where samples were one dispatch.
        "deepPaths": median((bench.get("sampleDeepPaths") or [-1])[warmup:] or [-1]),
        "passMs": {name: median(series[warmup:]) for name, series in (bench.get("passMs") or {}).items()},
        "phases": {
            "process": data["processMs"],
            "openStage": data["openStageMs"],
            "engine": data["engineMs"],
            "firstCall": render["firstCallMs"],
            "sceneUpdate": render["sceneUpdateMs"],
            "deviceUpdate": render["deviceUpdateMs"],
            "sampling": render["samplingMs"],
            "readback": render["readbackMs"],
        },
        "geometryBytes": render["geometryBytes"],
        "scene": bench.get("scene", {}),
        "seconds": seconds,
        "screenShare": screen,
    }
    if out["msPerSample"] > 0:
        out["megaSamplesPerSecond"] = render["pixels"] / out["msPerSample"] / 1000.0
    if "paths" in bench:
        out["paths"] = bench["paths"]
    return out


# ---------------------------------------------------------------------------------------------
# Many runs


def interval(values, rng):
    """A 95% bootstrap interval of the median."""
    if len(values) < 3:
        return [min(values), max(values)]
    medians = sorted(statistics.median(rng.choices(values, k=len(values))) for _ in range(2000))
    return [medians[50], medians[1949]]


def undisturbed(runs):
    """The runs to believe: the machine was free during them, and they agree with the best of them."""
    good = [r for r in runs if "error" not in r]
    calm = [r for r in good if not r.get("power")] or good
    if not calm:
        return []
    best = min(r["msPerSample"] for r in calm)
    return [r for r in calm if r["msPerSample"] <= best * SLOW[0] + SLOW[1]]


def summarise(runs):
    every = [r for r in runs if "error" not in r]
    if not every:
        return {"error": runs[0]["error"] if runs else "not run"}
    good = undisturbed(runs)
    times = [r["msPerSample"] for r in good]
    rng = random.Random(0)
    mid = statistics.median(times)
    summary = {
        "runs": len(every),
        "kept": len(good),
        "msPerSample": mid,
        "min": min(times),
        "max": max(times),
        "interval": interval(times, rng),
        "spread": (max(times) - min(times)) / mid if mid > 0 else 0.0,
        "wallMsPerSample": statistics.median(r["wallMsPerSample"] for r in good),
        "megaSamplesPerSecond": statistics.median(r.get("megaSamplesPerSecond", 0.0) for r in good),
        "drift": max(r["drift"] for r in good),
        "firstSampleMs": statistics.median(r["firstSampleMs"] for r in good),
        "pipelineExact": all(r["pipelineExact"] for r in good),
        "backend": good[0]["backend"],
        "resolution": good[0]["resolution"],
        "samples": good[0]["samples"],
        "phases": {k: statistics.median(r["phases"][k] for r in good) for k in good[0]["phases"]},
        "passMs": {k: statistics.median(r["passMs"].get(k, 0.0) for r in good) for k in good[0]["passMs"]},
        "scene": good[0]["scene"],
        "geometryBytes": good[0]["geometryBytes"],
        # Runs during which the machine was busy, hot or on battery, and runs slower than the best
        # with nothing seen: both are left out of every figure above.
        "disturbed": sum(1 for r in every if r.get("power")),
        "slowed": sum(1 for r in every if not r.get("power")) - len(good) if any(not r.get("power") for r in every) else 0,
    }
    if "paths" in good[0]:
        summary["paths"] = good[0]["paths"]
    return summary


def ms(value):
    return "%.2f" % value if value < 100 else "%.0f" % value


def table(rows, header):
    widths = [max(len(str(row[i])) for row in [header] + rows) for i in range(len(header))]
    lines = ["| " + " | ".join(str(c).ljust(w) for c, w in zip(row, widths)) + " |" for row in [header] + rows]
    lines.insert(1, "|" + "|".join("-" * (w + 2) for w in widths) + "|")
    return "\n".join(lines)


def report(result, compare=None):
    out = []
    names = [s for s in result["summary"]]
    configs = result["configs"]
    base = "full" if "full" in configs else configs[0]
    out.append("## Time of a sample (%s)\n" % base)
    rows = []
    for name in names:
        s = result["summary"][name].get(base)
        if not s:
            continue
        if "error" in s:
            rows.append([name, "failed", "", "", "", "", "", s["error"][:60]])
            continue
        notes = []
        if s.get("disturbed"):
            notes.append("%d runs disturbed" % s["disturbed"])
        if s.get("slowed"):
            notes.append("%d runs slowed" % s["slowed"])
        if not s["pipelineExact"]:
            notes.append("stand-in pipeline")
        if s["drift"] > 1.05:
            notes.append("slowed %.0f%% while running" % (100 * (s["drift"] - 1)))
        rows.append(
            [
                name,
                "%dx%d" % tuple(s["resolution"]),
                ms(s["msPerSample"]),
                "%s - %s" % (ms(s["interval"][0]), ms(s["interval"][1])),
                "%.1f%%" % (100 * s["spread"]),
                ms(s["wallMsPerSample"] - s["msPerSample"]) if s["backend"] != "cpu" else "",
                "%.1f" % s["megaSamplesPerSecond"],
                ", ".join(notes),
            ]
        )
    out.append(table(rows, ["scene", "pixels", "ms/sample", "95% interval", "spread", "wait ms", "Msamples/s", "notes"]))
    out.append("\nms/sample is the GPU's own time where the backend reports it (median over the runs of each run's median "
               "after warm-up); wait is what a sample costs beyond that on the host (encode, commit, wake).\n")

    out.append("## Around the samples (ms, %s)\n" % base)
    rows = []
    for name in names:
        s = result["summary"][name].get(base)
        if not s or "error" in s:
            continue
        p = s["phases"]
        rows.append([name, ms(p["openStage"]), ms(p["engine"]), ms(p["sceneUpdate"]), ms(p["deviceUpdate"]), ms(s["firstSampleMs"]),
                     ms(p["sampling"]), ms(p["process"]), "%.0f" % (s["geometryBytes"] / 2**20)])
    out.append(table(rows, ["scene", "open stage", "engine", "scene build", "device build", "first sample", "all samples", "process", "geometry MB"]))
    out.append("\nThe first sample waits for the pipeline compiled for the scene; what is left of the process is USD and Hydra.\n")

    others = [c for c in configs if c != base]
    if others and base == "full":
        out.append("## What each part costs: time with it left out, against the full path tracer\n")
        rows = []
        for name in names:
            full = result["summary"][name].get(base)
            if not full or "error" in full:
                continue
            row = [name, ms(full["msPerSample"])]
            for config in others:
                s = result["summary"][name].get(config)
                if not s or "error" in s:
                    row.append("failed" if s else "")
                    continue
                value = s["msPerSample"]
                if s["resolution"] != full["resolution"]:  # per pixel, for the resolutions to compare
                    pixels = s["resolution"][0] * s["resolution"][1] / (full["resolution"][0] * full["resolution"][1])
                    row.append("%s (%.0f%% a pixel)" % (ms(value), 100 * value / pixels / full["msPerSample"]))
                else:
                    row.append("%s (%+.0f%%)" % (ms(value), 100 * (value / full["msPerSample"] - 1)))
            rows.append(row)
        out.append(table(rows, ["scene", "full"] + others))
        out.append("\nThe differences do not add up: what is left out changes what the rest does (shorter paths, fewer "
                   "live values, other code the compiler can drop).\n")

    counted = [(n, c, result["summary"][n][c]) for n in names for c in configs if "paths" in result["summary"][n].get(c, {})]
    if counted:
        out.append("## What the paths do (CPU backend's counts, the same kernel)\n")
        rows = []
        for name, config, s in counted:
            p = s["paths"]
            paths = max(1, p["paths"])
            rays = sum(p["raysByDepth"])
            hits = sum(p["surfaceHitsByDepth"])
            lengths = p["lengths"]
            mean = sum(i * n for i, n in enumerate(lengths)) / paths
            ends = p["ends"]
            rows.append(
                [
                    name,
                    "%.2f" % (rays / paths),
                    "%.2f" % ((p["shadowRays"] + p["shadowNearestRays"]) / paths),
                    "%.2f" % (hits / paths),
                    "%.2f" % mean,
                    "%.2f" % (p["lightSamples"] / paths),
                    "%.2f" % (p["textureLookups"] / paths),
                    "%.1f" % (p["materialInstructions"] / max(1, p["materialPrograms"])),
                    "%.0f%%" % (100 * p["materialPrograms"] / max(1, hits)),
                    "%.0f/%.0f/%.0f/%.0f" % tuple(100 * ends[i] / paths for i in range(4)),
                    "%.0f%%" % (100 * p["raysByDepth"][0] / max(1, rays)),
                ]
            )
        out.append(table(rows, ["scene", "rays/path", "shadow rays/path", "shaded hits/path", "mean length", "light samples/path",
                                "texture lookups/path", "instr./program", "hits with program", "ends: miss/depth/roulette/absorbed %",
                                "camera rays of all"]))
        out.append("")

    if compare:
        out.append("## Against %s\n" % compare.get("label", "the other result"))
        rows = []
        for name in names:
            for config in configs:
                now, then = result["summary"][name].get(config), compare["summary"].get(name, {}).get(config)
                if not now or not then or "error" in now or "error" in then:
                    continue
                ratio = now["msPerSample"] / then["msPerSample"] if then["msPerSample"] > 0 else 0.0
                # Beyond what the runs of either differ among themselves by.
                noise = max(0.02, now["spread"], then["spread"])
                verdict = "faster" if ratio < 1 - noise else "slower" if ratio > 1 + noise else "same"
                rows.append([name, config, ms(then["msPerSample"]), ms(now["msPerSample"]), "%+.1f%%" % (100 * (ratio - 1)), verdict])
        out.append(table(rows, ["scene", "config", "before", "now", "change", ""]))
        out.append("")
    return "\n".join(out)


def main(argv):
    options = {"ucr": str(ROOT / "build" / "bin" / "ucr"), "set": "baseline", "repeats": None, "samples": None,
               "resolution": None, "scale": 1.0, "assets": os.environ.get("UCR_BENCH_ASSETS", str(Path.home() / "deps" / "scenes")),
               "work": str(ROOT / "build" / "bench"), "label": time.strftime("%Y%m%d-%H%M%S"), "compare": None, "pause": 0.0,
               "scenes": None, "tier": None, "configs": None, "list": False, "wait-idle": 10, "resume": False, "force": False}
    args = argv[1:]
    while args:
        arg = args.pop(0)
        name = arg[2:] if arg.startswith("--") else None
        if arg in ("-h", "--help") or name not in options:
            raise SystemExit(__doc__)
        if name in ("list", "resume", "force"):
            options[name] = True
            continue
        if not args:
            raise SystemExit("%s needs a value" % arg)
        options[name] = args.pop(0)

    class Args:
        pass

    a = Args()
    for key, value in options.items():
        setattr(a, key, value)
    a.scale, a.pause = float(a.scale), float(a.pause)
    a.samples = int(a.samples) if a.samples else None

    suite = json.loads((HERE / "suite.json").read_text())
    defaults = suite["defaults"]
    scenes = suite["scenes"]
    if a.scenes:
        wanted = a.scenes.split(",")
        missing = [w for w in wanted if w not in [s["name"] for s in scenes]]
        if missing:
            raise SystemExit("there is no scene %s" % ", ".join(missing))
        scenes = [s for s in scenes if s["name"] in wanted]
    if a.tier:
        scenes = [s for s in scenes if s["tier"] == a.tier]
    config_names = a.configs.split(",") if a.configs else suite["sets"].get(a.set)
    if not config_names or any(c not in suite["configs"] for c in config_names):
        raise SystemExit("configurations are %s; sets are %s" % (", ".join(suite["configs"]), ", ".join(suite["sets"])))
    repeats = int(a.repeats) if a.repeats else (1 if config_names == ["cpu"] else 5)
    if a.list:
        for s in scenes:
            print("%-12s %-10s %s" % (s["name"], s["tier"], s["stresses"]))
        for name in config_names:
            print("%-16s %s" % (name, suite["configs"][name]["about"]))
        return 0

    ucr = Path(a.ucr)
    if not ucr.exists():
        raise SystemExit("there is no %s: build the renderer, or say where it is with --ucr" % ucr)
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)

    state = power_state()
    for complaint in complaints(state):
        print("warning: %s; the times will not compare with others" % complaint)

    stages, skipped = {}, {}
    for scene in scenes:
        stage, why = prepare(scene, a, work)
        if stage:
            stages[scene["name"]] = stage
        else:
            skipped[scene["name"]] = why
            print("skipping %s: %s" % (scene["name"], why))
    scenes = [s for s in scenes if s["name"] in stages]

    results = work / "results"
    results.mkdir(exist_ok=True)
    saved = results / (a.label + ".json")
    result = {"schema": 1, "label": a.label, "machine": machine(), "power": state, "configs": config_names, "repeats": repeats,
              "skipped": skipped, "scale": a.scale, "seconds": 0.0, "runs": {}}
    if a.resume and saved.exists():
        before = json.loads(saved.read_text())
        if before["machine"].get("commit") != result["machine"]["commit"] or before.get("scale") != a.scale:
            raise SystemExit("%s is of another commit or scale: it cannot be gone on with" % saved)
        result["runs"], result["seconds"] = before["runs"], before.get("seconds", 0.0)
    for scene in scenes:
        for config_name in config_names:
            result["runs"].setdefault(scene["name"], {}).setdefault(config_name, [])

    def save(complete):
        result["complete"] = complete
        result["summary"] = {s["name"]: {c: summarise(result["runs"][s["name"]][c]) for c in config_names} for s in scenes}
        saved.write_text(json.dumps(result, indent=1))

    def attempt(scene, config_name, place, busy):
        started = time.monotonic()
        one = run(ucr, stages[scene["name"]], scene, suite["configs"][config_name], a, defaults)
        result["seconds"] += time.monotonic() - started
        one["power"] = busy + complaints(power_state())
        if one.get("screenShare", 0.0) > BUSY_SCREEN and one.get("backend") != "cpu":
            one["power"].append("screen redrawn, window server at %.0f%% of a core" % one["screenShare"])
        result["runs"][scene["name"]][config_name].append(one)
        text = "failed: " + one["error"] if "error" in one else "%s ms/sample, screen %.1f%%" % (ms(one["msPerSample"]), one["screenShare"])
        print("[%s] %s %s: %s%s" % (place, scene["name"], config_name, text,
                                    "  (" + ", ".join(one["power"]) + ")" if one["power"] else ""), flush=True)
        save(False)
        time.sleep(a.pause)

    total = repeats * len(scenes) * len(config_names)
    count = 0
    stopped = None
    for repeat in range(repeats):
        for scene in scenes:
            for config_name in config_names:
                count += 1
                runs = result["runs"][scene["name"]][config_name]
                if stopped or len(runs) > repeat:  # there from the run this one goes on with
                    continue
                busy = wait_free(float(options["wait-idle"]), a.force)
                if busy is None:
                    stopped = "the machine stayed busy (%s)" % ", ".join(others() or ["it is free now"])
                    continue
                attempt(scene, config_name, "%d/%d" % (count, total), busy)
    # What has no two runs that agree was disturbed in a way nothing showed: run it again.
    for extra in range(EXTRA_ROUNDS if repeats > 1 else 0):
        again = [(s, c) for s in scenes for c in config_names
                 if len(undisturbed(result["runs"][s["name"]][c])) < 2 and not all("error" in r for r in result["runs"][s["name"]][c])]
        for index, (scene, config_name) in enumerate(again):
            if stopped:
                break
            busy = wait_free(float(options["wait-idle"]), a.force)
            if busy is None:
                stopped = "the machine stayed busy (%s)" % ", ".join(others() or ["it is free now"])
                break
            attempt(scene, config_name, "again %d, %d/%d" % (extra + 1, index + 1, len(again)), busy)
    save(stopped is None)
    if stopped:
        done = sum(len(c) for s in result["runs"].values() for c in s.values())
        print("stopped after %d of %d runs: %s. Go on with --label %s --resume" % (done, total, stopped, a.label))
        return 2

    compare = json.loads(Path(a.compare).read_text()) if a.compare else None
    text = "# usdcc Render benchmark %s\n\n%s, %s, %s GB, %s; commit %s%s; %d runs each\n\n" % (
        a.label,
        result["machine"].get("chip", ""),
        result["machine"].get("os", result["machine"]["platform"]),
        result["machine"].get("memoryGB", "?"),
        ", ".join(complaints(state)) or "mains power, no thermal limit",
        result["machine"]["commit"][:10],
        " with local changes" if result["machine"]["dirty"] else "",
        repeats,
    ) + report(result, compare)
    (results / (a.label + ".md")).write_text(text)
    print("\n" + text)
    print("written: %s and .md" % (results / (a.label + ".json")))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))

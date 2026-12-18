# Convergence of usdcc Render against a converged reference: renders a stage at several sample
# counts with given settings and prints the error of each and the time it took. Used for path
# guiding (docs/ARCHITECTURE.md §13.2). Run with a Python that has numpy and OpenImageIO
# (Blender's will do):
#
#   python3 convergence.py --plugin build/plugin/usd --stage s.usda --camera /World/Camera \
#       --reference ref.exr --reference-samples 65536 --samples 16,64,256,1024,4096 \
#       --set ucr:pathGuiding=1 --out /tmp/runs --label guided
#
# Render the reference with another ucr:seed than the runs (they use seed 0): with the same
# seed its first samples are theirs, and the runs look better than they are the more samples
# they take.
#
# Settings go on a UsdRenderSettings prim of a layer over the stage; clamping and the glossy
# filter are off unless set, so every configuration converges to the same image. Time is
# usdrecord's render time (UCR_VERBOSE) less that of a 1-sample render, which pays for loading
# and pipeline compilation. Errors, relative to the reference:
#   relMSE  mean over pixels of (x - r)^2 / (r^2 + 0.01), less the reference's own share
#   relMAE  mean absolute error over the mean
# and t * relMSE, the time to a fixed error (lower is better).
import argparse, os, re, subprocess, sys
import numpy as np, OpenImageIO as oiio

p = argparse.ArgumentParser()
p.add_argument("--plugin", required=True)
p.add_argument("--stage", required=True)
p.add_argument("--camera", required=True)
p.add_argument("--reference", required=True)
p.add_argument("--reference-samples", type=int, required=True)
p.add_argument("--samples", default="16,64,256,1024,4096")
p.add_argument("--width", type=int, default=640)
p.add_argument("--set", action="append", default=[], help="setting=value, e.g. ucr:pathGuiding=1")
p.add_argument("--out", required=True)
p.add_argument("--label", required=True)
p.add_argument("--usd", default=os.path.expanduser("~/deps/usd-26.11"))
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)

def attr(setting):
    key, value = setting.split("=")
    kind = "bool" if key == "ucr:pathGuiding" else ("int" if key in ("ucr:maxBounces",) else "float")
    return f"    {kind} {key} = {value}\n"

def render(n):
    settings = {"ucr:clampIndirect": "0", "ucr:glossyFilter": "0"}
    for s in a.set:
        k, v = s.split("=")
        settings[k] = v
    layer = os.path.join(a.out, f"{a.label}_{n}.usda")
    with open(layer, "w") as f:
        f.write(f'#usda 1.0\n(\n    subLayers = [@{os.path.abspath(a.stage)}@]\n)\n'
                'def RenderSettings "ConvergenceSettings"\n{\n'
                f"    int ucr:maxSamples = {n}\n    float ucr:noiseThreshold = 0\n"
                + "".join(attr(f"{k}={v}") for k, v in settings.items()) + "}\n")
    image = os.path.join(a.out, f"{a.label}_{n}.exr")
    env = dict(os.environ, PXR_PLUGINPATH_NAME=os.path.abspath(a.plugin), UCR_VERBOSE="1",
               PYTHONPATH=os.path.join(a.usd, "lib/python3.13/site-packages"))
    out = subprocess.run([os.path.join(a.usd, "bin/usdrecord"), "--colorCorrectionMode", "disabled",
                          "--disableCameraLight", "-rs", "/ConvergenceSettings", "--camera", a.camera,
                          "--imageWidth", str(a.width), "-r", "usdcc Render", layer, image],
                         env=env, capture_output=True, text=True)
    m = re.search(r"(\d+) samples in ([0-9.]+) s", out.stdout + out.stderr)
    if not m:
        sys.exit(f"render failed:\n{out.stdout}\n{out.stderr}")
    return image, float(m.group(2))

def load(path):
    return oiio.ImageBuf(path).get_pixels(oiio.FLOAT)[..., :3].astype(np.float64)

ref = load(a.reference)
refLum = ref.mean(-1)
# Twice: the first run may compile this variant's pipelines, which later runs find cached.
render(1)
_, t1 = render(1)
print(f"{a.label}: 1 sample in {t1:.3f} s (subtracted)")
for n in [int(s) for s in a.samples.split(",")]:
    image, t = render(n)
    img = load(image)
    share = 1.0 + n / a.reference_samples  # the reference's noise, n/N of the render's
    relmse = np.mean(((img - ref) ** 2).mean(-1) / (refLum ** 2 + 0.01)) / share
    relmae = np.mean(np.abs(img - ref)) / ref.mean()
    dt = max(t - t1, 1e-6)
    print(f"{a.label:10s} n={n:6d} t={dt:8.3f}s relMSE={relmse:.5f} relMAE={relmae:.4f} "
          f"t*relMSE={dt * relmse:.5f} bias={(img.mean() - ref.mean()) / ref.mean():+.4f}", flush=True)

# Noise of renders against a reference of the same renderer, relative to the reference's mean
# (renderers convert UsdLux units differently): RMSE corrected for the reference's own noise,
# mean absolute error (robust to the odd firefly), and each times the render time squared, the
# time to a fixed noise (lower is better). Run with Blender's Python (numpy, OpenImageIO):
#   python3 noise.py ref.exr <ref samples> render.exr:<samples>:<seconds> ...
import sys, numpy as np, OpenImageIO as oiio
def load(p): return oiio.ImageBuf(p).get_pixels(oiio.FLOAT)[..., :3].astype(np.float64)
ref_path, nref = sys.argv[1], int(sys.argv[2])
ref = load(ref_path)
for arg in sys.argv[3:]:
    path, n, t = arg.split(':'); n = int(n); t = float(t)
    img = load(path)
    rmse = np.sqrt(np.mean((img - ref) ** 2))
    rel = rmse / ref.mean() / np.sqrt(1 + n / nref)
    mae = np.mean(np.abs(img - ref)) / ref.mean()
    # time to unit relative variance: lower is better
    print(f"{path.split('/')[-1]:12s} n={n:5d} t={t:6.3f}s  relRMSE={rel:.4f}  bias={(img.mean() - ref.mean()) / ref.mean():+.4f}  t*rel^2={t * rel * rel * 1000:.3f}  relMAE={mae:.4f}  t*mae^2={t * mae * mae * 1000:.3f}  max={img.max():.1f}")

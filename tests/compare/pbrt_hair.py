# pbrt-v4's hair scenes as OpenUSD stages, and this renderer's images of them against pbrt's.
#
# The scenes are hair/ and images/hair/ of https://github.com/mmp/pbrt-v4-scenes. Their hair is Cem
# Yuksel's, for non-commercial use, so neither they nor what this writes belongs in this repository. Run
# with a Python that has numpy, OpenImageIO and OpenUSD (Blender's will do):
#
#   python3 pbrt_hair.py convert --scenes ~/deps/scenes/pbrt-v4-hair
#   python3 pbrt_hair.py compare --scenes ~/deps/scenes/pbrt-v4-hair --ucr build/bin/ucr --out /tmp/hair
#
# What stands for what:
#   - A Bezier curve of pbrt's is a curve of one segment here. pbrt's strands are made of ones that lie
#     over each other (each starts one point after the one before), and stay so.
#   - beta_m, beta_n and eumelanin go through the same formulas in MaterialX (chiang_hair_roughness) and
#     pbrt. The cuticles' tilt, alpha degrees, is a cuticle_angle of 0.5 - alpha / 180.
#   - The environment is resampled from pbrt's equal-area square to a latlong map, turned into the world.
#     The film's ISO of 400 is an intensity of 4.
#
# What keeps the images apart (2027-01-01, hair's brightness over pbrt's: 1.00 for black hair, 1.02 to
# 1.05 for brown, 1.04 to 1.09 for fair), found with a pbrt-v4 (b606ad9) built here. Each to 1 or 2%:
#                                                hair-eumel-0.3   hair-blonde-50-bounces
#   pbrt without the film's clamp at 50                     +1%                      +6%
#   pbrt in RGB, as this renderer, not spectra              +5%                      +4%
#   this renderer against that                              +3%                      -3%
#   - RGB was had of pbrt a channel at a time, with the same absorption at every wavelength.
#   - pbrt lights a strand as if its two sides were swapped (https://github.com/mmp/pbrt-v4/issues/570):
#     the sun's highlight is on the side away from it. With its strands mirrored the same way this renderer
#     is within 0.2% of pbrt in RGB on hair-eumel-0.3.
import argparse, gzip, os, re, subprocess, sys, time
import numpy as np, OpenImageIO as oiio

EUMELANIN = np.array([0.419, 0.697, 1.37])


def numbers(text, *names):
    """The values of a pbrt parameter, or None."""
    for name in names:
        m = re.search(r'"\s*(?:float|integer|rgb|string)\s+%s"\s*(?:\[([^\]]*)\]|(\S+))' % name, text)
        if m:
            return (m.group(1) or m.group(2)).split()
    return None


def scalar(text, name, default):
    v = numbers(text, name)
    return float(v[0]) if v else default


def matrix(axis, degrees):
    a = np.radians(degrees)
    c, s = np.cos(a), np.sin(a)
    return np.array({"x": [[1, 0, 0], [0, c, -s], [0, s, c]], "z": [[c, -s, 0], [s, c, 0], [0, 0, 1]]}[axis])


def convert_curves(source, target):
    from pxr import Usd, UsdGeom, Vt, Gf
    data = gzip.open(source).read()
    count = data.count(b"Shape")
    # Twelve coordinates and two widths a curve. The names' digits would count as numbers.
    for name in (b"point3", b"width0", b"width1"):
        data = data.replace(name, b"")
    keep = bytearray(b" " * 256)
    for c in b"0123456789.-":
        keep[c] = c
    # Exponents, which are the only letters between digits.
    data = re.sub(rb"(?<=\d)e(?=[-+\d])", b"\x01", data)
    keep[1] = ord("e")
    values = np.fromstring(data.translate(bytes(keep)), dtype=np.float32, sep=" ")
    if values.size != count * 14:
        sys.exit("%s: %d values for %d curves" % (source, values.size, count))
    values = values.reshape(count, 14)
    points = values[:, :12].reshape(-1, 3)
    stage = Usd.Stage.CreateNew(target)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    curves = UsdGeom.BasisCurves.Define(stage, "/Hair")
    curves.CreateTypeAttr(UsdGeom.Tokens.cubic)
    curves.CreateBasisAttr(UsdGeom.Tokens.bezier)
    curves.CreateWrapAttr(UsdGeom.Tokens.nonperiodic)
    curves.CreateCurveVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(count, 4, np.int32)))
    curves.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(points)))
    curves.CreateWidthsAttr(Vt.FloatArray.FromNumpy(values[:, 12:].ravel().copy()))
    curves.SetWidthsInterpolation(UsdGeom.Tokens.varying)
    half = 0.5 * float(values[:, 12:].max())
    curves.CreateExtentAttr([Gf.Vec3f(*(points.min(0) - half).tolist()), Gf.Vec3f(*(points.max(0) + half).tolist())])
    stage.SetDefaultPrim(curves.GetPrim())
    stage.Save()
    print("%s: %d curves" % (target, count))


def equal_area(d):
    """pbrt's EqualAreaSphereToSquare, exactly."""
    x, y, z = np.abs(d[..., 0]), np.abs(d[..., 1]), np.abs(d[..., 2])
    r = np.sqrt(np.maximum(1 - z, 0))
    phi = np.arctan2(y, x) * 2 / np.pi
    v = phi * r
    u = r - v
    south = d[..., 2] < 0
    u, v = np.where(south, 1 - v, u), np.where(south, 1 - u, v)
    return (np.copysign(u, d[..., 0]) + 1) / 2, (np.copysign(v, d[..., 1]) + 1) / 2


def convert_environment(source, target, world_from_light, width=4096):
    image = oiio.ImageBuf(source).get_pixels(oiio.FLOAT)[..., :3]
    size = image.shape[0]
    height = width // 2
    s, t = np.meshgrid((np.arange(width) + 0.5) / width, (np.arange(height) + 0.5) / height)
    # Where UsdLux has the texel: src/kernel/light/dome.h, ucr_dome_direction.
    lon, lat = (1 - 2 * s) * np.pi, (0.5 - t) * np.pi
    world = np.stack([np.cos(lat) * np.sin(lon), np.sin(lat), np.cos(lat) * np.cos(lon)], -1)
    u, v = equal_area(world @ world_from_light)  # the inverse of a rotation, from the right
    pick = lambda a: np.clip((a * size).astype(int), 0, size - 1)
    out = image[pick(v), pick(u)].astype(np.float32)
    buf = oiio.ImageBuf(oiio.ImageSpec(width, height, 3, "float"))
    buf.set_pixels(oiio.ROI(), np.ascontiguousarray(out))
    buf.specmod().attribute("compression", "zip")
    if not buf.write(target):
        sys.exit(buf.geterror())
    print("%s: mean %s" % (target, out.mean((0, 1))))


def convert_scene(source, folder, name):
    from pxr import Usd, UsdGeom, UsdLux, UsdShade, UsdRender, Sdf, Gf
    text = re.sub(r"#.*", "", open(source).read())
    view = np.array([float(x) for x in re.search(r"Transform \[([^\]]*)\]", text).group(1).split()]).reshape(4, 4)
    # Row vectors, as Gf has them. pbrt's camera looks along +z and USD's along -z.
    world_from_camera = np.linalg.inv(view)
    camera_xform = np.diag([1.0, 1.0, -1.0, 1.0]) @ world_from_camera
    stage = Usd.Stage.CreateNew(os.path.join(folder, name + ".usda"))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())

    camera = UsdGeom.Camera.Define(stage, "/World/Camera")
    camera.MakeMatrixXform().Set(Gf.Matrix4d(*camera_xform.ravel().tolist()))
    camera.CreateFocalLengthAttr(50.0)
    aperture = 100.0 * np.tan(np.radians(scalar(text, "fov", 90.0)) / 2)
    camera.CreateHorizontalApertureAttr(float(aperture))
    camera.CreateVerticalApertureAttr(float(aperture))
    camera.CreateClippingRangeAttr(Gf.Vec2f(0.1, 1000.0))

    dome = UsdLux.DomeLight.Define(stage, "/World/Dome")
    dome.CreateIntensityAttr(scalar(text, "iso", 100.0) / 100.0)
    dome.CreateTextureFileAttr("./sunflowers_latlong.exr")
    dome.CreateTextureFormatAttr(UsdLux.Tokens.latlong)

    def shader(path, kind, **inputs):
        s = UsdShade.Shader.Define(stage, "/World/Looks/" + path)
        s.CreateIdAttr(kind)
        for key, (type_name, value) in inputs.items():
            i = s.CreateInput(key, type_name)
            i.ConnectToSource(value) if isinstance(value, UsdShade.Output) else i.Set(value)
        return s

    T = Sdf.ValueTypeNames
    material = re.search(r'Material "hair"([^\n]*)', text).group(1)
    rough = shader("Hair/Roughness", "ND_chiang_hair_roughness",
                   longitudinal=(T.Float, max(scalar(material, "beta_m", 0.3), 0.01)),
                   azimuthal=(T.Float, max(scalar(material, "beta_n", 0.3), 0.01)),
                   scale_TT=(T.Float, 0.5), scale_TRT=(T.Float, 2.0))
    absorb = EUMELANIN * scalar(material, "eumelanin", 1.3)
    bsdf = shader("Hair/Bsdf", "ND_chiang_hair_bsdf",
                  tint_R=(T.Color3f, Gf.Vec3f(1)), tint_TT=(T.Color3f, Gf.Vec3f(1)), tint_TRT=(T.Color3f, Gf.Vec3f(1)),
                  ior=(T.Float, scalar(material, "eta", 1.55)),
                  cuticle_angle=(T.Float, 0.5 - scalar(material, "alpha", 2.0) / 180.0),
                  absorption_coefficient=(T.Vector3f, Gf.Vec3f(*absorb.tolist())),
                  **{lobe: (T.Float2, rough.CreateOutput(lobe, T.Float2))
                     for lobe in ("roughness_R", "roughness_TT", "roughness_TRT")})
    surface = shader("Hair/Surface", "ND_surface", bsdf=(T.Token, bsdf.CreateOutput("out", T.Token)))
    hair_look = UsdShade.Material.Define(stage, "/World/Looks/Hair")
    hair_look.CreateSurfaceOutput("mtlx").ConnectToSource(surface.CreateOutput("out", T.Token))

    geometry = re.search(r'Include "geometry/([\w-]+)\.pbrt\.gz"', text).group(1)
    hair = UsdGeom.BasisCurves.Define(stage, "/World/Hair")
    hair.GetPrim().GetReferences().AddReference("./%s.usdc" % geometry)
    UsdShade.MaterialBindingAPI.Apply(hair.GetPrim()).Bind(hair_look)

    # The head: a grey ball placed from the camera.
    at, radius = re.search(r'Translate ([-\d. ]+)\s+Shape "sphere"\s+"float radius" ([\d.]+)', text).groups()
    center = np.append([float(x) for x in at.split()], 1.0) @ world_from_camera
    ball = UsdGeom.Sphere.Define(stage, "/World/Ball")
    ball.CreateRadiusAttr(float(radius))
    ball.CreateExtentAttr([Gf.Vec3f(-float(radius)), Gf.Vec3f(float(radius))])
    ball.AddTranslateOp().Set(Gf.Vec3d(*center[:3].tolist()))
    grey = shader("Grey/Surface", "ND_open_pbr_surface_surfaceshader", base_color=(T.Color3f, Gf.Vec3f(0.1)),
                  base_weight=(T.Float, 1.0), specular_weight=(T.Float, 0.0))
    grey_look = UsdShade.Material.Define(stage, "/World/Looks/Grey")
    grey_look.CreateSurfaceOutput("mtlx").ConnectToSource(grey.CreateOutput("out", T.Token))
    UsdShade.MaterialBindingAPI.Apply(ball.GetPrim()).Bind(grey_look)

    settings = UsdRender.Settings.Define(stage, "/Render/Settings")
    stage.SetMetadata("renderSettingsPrimPath", "/Render/Settings")
    size = [int(numbers(text, k)[1 if numbers(text, k)[0] == "[" else 0]) for k in ("xresolution", "yresolution")]
    settings.CreateResolutionAttr(Gf.Vec2i(*size))
    settings.CreateCameraRel().SetTargets(["/World/Camera"])
    for key, kind, value in (("ucr:maxBounces", T.Int, int(scalar(text, "maxdepth", 5))),
                             ("ucr:clampIndirect", T.Float, 0.0), ("ucr:glossyFilter", T.Float, 0.0),
                             ("ucr:noiseThreshold", T.Float, 0.0)):
        settings.GetPrim().CreateAttribute(key, kind).Set(value)
    stage.Save()
    print("%s: %s, absorption %s, %d bounces" % (name, geometry, absorb.round(3), scalar(text, "maxdepth", 5)))


def scenes(folder):
    """Those whose strands are hair, not coateddiffuse."""
    at = os.path.join(folder, "hair")
    return [f[:-5] for f in sorted(os.listdir(at))
            if f.endswith(".pbrt") and re.search(r'^Material "hair"', open(os.path.join(at, f)).read(), re.M)]


def convert(a):
    out = os.path.join(a.scenes, "usd")
    os.makedirs(out, exist_ok=True)
    for name in ("straight-hair", "curly-hair"):
        target = os.path.join(out, name + ".usdc")
        if not os.path.exists(target):
            convert_curves(os.path.join(a.scenes, "hair/geometry", name + ".pbrt.gz"), target)
    convert_environment(os.path.join(a.scenes, "hair/textures/sunflowers_equiarea_blurred.exr"),
                        os.path.join(out, "sunflowers_latlong.exr"), matrix("x", -120) @ matrix("z", 120))
    for name in scenes(a.scenes):
        convert_scene(os.path.join(a.scenes, "hair", name + ".pbrt"), out, name)


def read(path, size):
    """RGB, averaged over blocks down to size."""
    image = oiio.ImageBuf(path).get_pixels(oiio.FLOAT)[..., :3]
    k = image.shape[0] // size
    return image[: size * k, : size * k].reshape(size, k, size, k, 3).mean((1, 3))


def blocks(image, k):
    h, w = image.shape[0] // k, image.shape[1] // k
    return image[: h * k, : w * k].reshape(h, k, w, k, 3).mean((1, 3))


def compare(a):
    os.makedirs(a.out, exist_ok=True)
    print("%-24s %8s  %-23s %-23s %8s %8s %8s" % ("", "sky", "hair, pbrt", "hair, ours / pbrt", "luma", "8x8", "seconds"))
    for name in a.only.split(",") if a.only else scenes(a.scenes):
        image = os.path.join(a.out, name + ".exr")
        command = [a.ucr, "-q", "-o", image, "-r", "%dx%d" % (a.size, a.size), "-n", str(a.samples)]
        for s in a.set:
            command += ["--set", s]
        env = dict(os.environ, PXR_PLUGINPATH_NAME=os.path.abspath(a.plugin))
        start = time.time()
        r = subprocess.run(command + [os.path.join(a.scenes, "usd", name + ".usda")], env=env, capture_output=True, text=True)
        seconds = time.time() - start
        if r.returncode:
            sys.exit(r.stdout + r.stderr)
        ours, theirs = read(image, a.size), read(os.path.join(a.scenes, "images/hair", name + ".exr"), a.size)
        # Hair is where the hair is in both images: the middle of the head. The sky is the rows above it.
        n = a.size
        hair = (slice(int(0.3 * n), int(0.7 * n)), slice(int(0.35 * n), int(0.65 * n)))
        sky = (slice(0, int(0.05 * n)), slice(0, n))
        luma = np.array([0.2126, 0.7152, 0.0722])
        mine, his = ours[hair].mean((0, 1)), theirs[hair].mean((0, 1))
        bo, bt = blocks(ours[hair], 8) @ luma, blocks(theirs[hair], 8) @ luma
        print("%-24s %8.3f  %-23s %-23s %8.3f %8.3f %8.1f" % (
            name, ours[sky].mean() / theirs[sky].mean(), " ".join("%.4f" % x for x in his),
            " ".join("%.3f" % x for x in mine / his), (mine @ luma) / (his @ luma),
            np.abs(bo - bt).mean() / bt.mean(), seconds), flush=True)
        # Side by side, pbrt's on the left, for looking at.
        side = np.clip(np.concatenate([theirs, ours], 1), 0, 1) ** (1 / 2.2)
        buf = oiio.ImageBuf(oiio.ImageSpec(side.shape[1], side.shape[0], 3, "uint8"))
        buf.set_pixels(oiio.ROI(), np.ascontiguousarray(side.astype(np.float32)))
        buf.write(os.path.join(a.out, name + ".png"))


p = argparse.ArgumentParser()
p.add_argument("what", choices=("convert", "compare"))
p.add_argument("--scenes", default=os.path.expanduser("~/deps/scenes/pbrt-v4-hair"))
p.add_argument("--ucr", default="build/bin/ucr")
p.add_argument("--plugin", default="build/plugin/usd")
p.add_argument("--out", default="/tmp/pbrt_hair")
p.add_argument("--only", default="", help="scenes, separated by commas")
p.add_argument("--size", type=int, default=512)
p.add_argument("--samples", type=int, default=128)
p.add_argument("--set", action="append", default=[], help="NAME=VALUE for ucr")
args = p.parse_args()
{"convert": convert, "compare": compare}[args.what](args)

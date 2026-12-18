# A copy of a scene with its Spheres and Cubes as Meshes, for Blender, which binds materials to
# meshes only; it also drops /World/Lights/Tube (Blender imports cylinder lights as points).
#   PYTHONPATH=<usd>/lib/python3.13/site-packages python3.13 to_meshes.py in.usda out.usda
import math, sys
from pxr import Usd, UsdGeom, Sdf, Gf
src, dst = sys.argv[1:3]
Sdf.Layer.FindOrOpen(src).Export(dst)
stage = Usd.Stage.Open(dst)
def sphere(r, nu=96, nv=48):
    pts, counts, idx = [], [], []
    for j in range(nv + 1):
        t = math.pi * j / nv
        for i in range(nu):
            p = 2 * math.pi * i / nu
            pts.append(Gf.Vec3f(r * math.sin(t) * math.cos(p), r * math.cos(t), r * math.sin(t) * math.sin(p)))
    for j in range(nv):
        for i in range(nu):
            a, b = j * nu + i, j * nu + (i + 1) % nu
            counts.append(4); idx += [a, b, b + nu, a + nu]
    return pts, counts, idx, [Gf.Vec3f(*(p / r)) for p in pts]
def cube(s):
    h = s / 2; pts, counts, idx, nrm = [], [], [], []
    for axis in range(3):
        for sign in (1, -1):
            n = [0, 0, 0]; n[axis] = sign
            u = [0, 0, 0]; u[(axis + 1) % 3] = 1
            v = [0, 0, 0]; v[(axis + 2) % 3] = 1
            base = len(pts)
            for du, dv in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                pts.append(Gf.Vec3f(*[h * (n[k] + du * u[k] + dv * v[k]) for k in range(3)]))
                nrm.append(Gf.Vec3f(*n))
            counts.append(4); idx += [base, base + 1, base + 2, base + 3] if sign > 0 else [base, base + 3, base + 2, base + 1]
    return pts, counts, idx, nrm
for prim in list(stage.Traverse()):
    if prim.GetTypeName() not in ("Sphere", "Cube"):
        continue
    if prim.GetTypeName() == "Sphere":
        pts, counts, idx, nrm = sphere(UsdGeom.Sphere(prim).GetRadiusAttr().Get())
    else:
        pts, counts, idx, nrm = cube(UsdGeom.Cube(prim).GetSizeAttr().Get())
    for name in ("radius", "size", "extent"):
        if prim.HasAttribute(name):
            prim.RemoveProperty(name)
    prim.SetTypeName("Mesh")
    m = UsdGeom.Mesh(prim)
    m.CreatePointsAttr(pts); m.CreateFaceVertexCountsAttr(counts); m.CreateFaceVertexIndicesAttr(idx)
    m.CreateNormalsAttr(nrm); m.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    m.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
# Blender has no cylinder light (it imports one as a point light), so the comparison goes without.
tube = stage.GetPrimAtPath("/World/Lights/Tube")
if tube:
    tube.SetActive(False)
stage.GetRootLayer().Save()

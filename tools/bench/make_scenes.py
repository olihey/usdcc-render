"""Writes the benchmark suite's generated scenes (docs/BENCHMARKS.md), with the standard library only.

Each scene loads one part of the renderer far more than the others, so that a change's effect on
that part shows: many lights, many instances, dense displaced geometry, hair, motion blur, glass,
textures and procedural materials. They are made, not kept in the repository, because they are
large and their only content is their size.

Usage: python3 make_scenes.py OUTPUT_FOLDER [--scale S] [scene ...]

--scale multiplies the counts (lights, instances, curves ...): 1 is the suite's, 0.1 a quick check.
A scene that is there already with the same scale is left alone.
"""

import math
import random
import struct
import sys
import zlib
from pathlib import Path

VERSION = 4  # of the scenes: a change here makes them again


# ---------------------------------------------------------------------------------------------
# USD text


def vec(v):
    return "(" + ", ".join("%.5g" % c for c in v) + ")"


def vecs(values):
    return "[" + ", ".join(vec(v) for v in values) + "]"


def ints(values):
    return "[" + ", ".join(str(int(v)) for v in values) + "]"


def header(doc, up="Y", frames=None):
    time = "    startTimeCode = %d\n    endTimeCode = %d\n    timeCodesPerSecond = 24\n" % frames if frames else ""
    return '#usda 1.0\n(\n    defaultPrim = "World"\n    doc = "%s"\n    metersPerUnit = 1\n%s    upAxis = "%s"\n)\n\n' % (
        doc,
        time,
        up,
    )


def camera(position, pitch, yaw=0.0, focal=35.0, extra=""):
    """A camera at position looking along -Z, turned by yaw about Y and then pitched (degrees)."""
    return """    def Camera "Camera"
    {
        float2 clippingRange = (0.05, 10000)
        float focalLength = %g
        float horizontalAperture = 36
        float verticalAperture = 20.25
%s        double3 xformOp:translate = %s
        float xformOp:rotateY = %g
        float xformOp:rotateX = %g
        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateY", "xformOp:rotateX"]
    }

""" % (focal, extra, vec(position), yaw, pitch)


def mesh(name, points, counts, indices, st=None, material=None, xform="", subdivision="none", extra="", smooth=False):
    text = '    def Mesh "%s"' % name
    if material:
        text += ' (\n        prepend apiSchemas = ["MaterialBindingAPI"]\n    )'
    text += "\n    {\n"
    text += "        int[] faceVertexCounts = %s\n" % ints(counts)
    text += "        int[] faceVertexIndices = %s\n" % ints(indices)
    text += "        point3f[] points = %s\n" % vecs(points)
    if st:
        text += '        texCoord2f[] primvars:st = %s (\n            interpolation = "vertex"\n        )\n' % vecs(st)
    if smooth:  # a sphere about its own origin: the normals are the points' directions
        lengths = [math.sqrt(sum(c * c for c in p)) or 1.0 for p in points]
        normals = [tuple(c / l for c in p) for p, l in zip(points, lengths)]
        text += '        normal3f[] normals = %s (\n            interpolation = "vertex"\n        )\n' % vecs(normals)
    if material:
        text += "        rel material:binding = </World/Looks/%s>\n" % material
    text += '        uniform token subdivisionScheme = "%s"\n' % subdivision
    return text + xform + extra + "    }\n\n"


def translate(position, scale=None, indent="        "):
    text = indent + "double3 xformOp:translate = %s\n" % vec(position)
    order = '"xformOp:translate"'
    if scale is not None:
        text += indent + "float3 xformOp:scale = %s\n" % vec(scale)
        order += ', "xformOp:scale"'
    return text + indent + "uniform token[] xformOpOrder = [%s]\n" % order


def sphere(rings, segments, radius=1.0):
    """A UV sphere of quads with triangles at the poles: about 2 * rings * segments triangles."""
    points, st = [], []
    for r in range(rings + 1):
        phi = math.pi * r / rings
        for s in range(segments + 1):
            theta = 2.0 * math.pi * s / segments
            points.append(
                (radius * math.sin(phi) * math.cos(theta), radius * math.cos(phi), radius * math.sin(phi) * math.sin(theta))
            )
            st.append((s / segments, 1.0 - r / rings))
    counts, indices = [], []
    row = segments + 1
    for r in range(rings):
        for s in range(segments):
            a, b = r * row + s, r * row + s + 1
            c, d = (r + 1) * row + s + 1, (r + 1) * row + s
            if r == 0:
                counts.append(3)
                indices += [a, c, d]
            elif r == rings - 1:
                counts.append(3)
                indices += [a, b, d]
            else:
                counts.append(4)
                indices += [a, b, c, d]
    return points, counts, indices, st


def box():
    points = [(x, y, z) for y in (-1, 1) for z in (-1, 1) for x in (-1, 1)]
    indices = [0, 1, 3, 2, 4, 6, 7, 5, 0, 4, 5, 1, 2, 3, 7, 6, 0, 2, 6, 4, 1, 5, 7, 3]
    return points, [4] * 6, indices


def grid(cells, size, y=0.0):
    """A square of cells x cells quads in the xz plane, facing up."""
    points, st = [], []
    for j in range(cells + 1):
        for i in range(cells + 1):
            points.append((size * (i / cells - 0.5), y, size * (j / cells - 0.5)))
            st.append((i / cells, 1.0 - j / cells))
    counts, indices = [], []
    row = cells + 1
    for j in range(cells):
        for i in range(cells):
            a = j * row + i
            counts.append(4)
            indices += [a, a + row, a + row + 1, a + 1]
    return points, counts, indices, st


def ground(size, material="Ground", cells=1):
    return mesh("Ground", *grid(cells, size), material=material)


def preview(name, color, roughness=0.5, metallic=0.0, extra=""):
    return """        def Material "%s"
        {
            token outputs:surface.connect = </World/Looks/%s/Surface.outputs:surface>

            def Shader "Surface"
            {
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:diffuseColor = %s
                float inputs:metallic = %g
                float inputs:roughness = %g
%s                token outputs:surface
            }
        }

""" % (name, name, vec(color), metallic, roughness, extra)


def openpbr(name, inputs, nodes=""):
    lines = "".join("                %s\n" % line for line in inputs)
    return """        def Material "%s"
        {
            token outputs:mtlx:surface.connect = </World/Looks/%s/Surface.outputs:out>

            def Shader "Surface"
            {
                uniform token info:id = "ND_open_pbr_surface_surfaceshader"
%s                token outputs:out
            }
%s        }

""" % (name, name, lines, nodes)


def looks(materials):
    return '    def Scope "Looks"\n    {\n' + "".join(materials) + "    }\n\n"


def dome(intensity=1.0, color=(0.75, 0.85, 1.0)):
    return '    def DomeLight "Sky"\n    {\n        color3f inputs:color = %s\n        float inputs:intensity = %g\n    }\n\n' % (
        vec(color),
        intensity,
    )


def sun(intensity=3.0, pitch=-50.0, yaw=35.0):
    return """    def DistantLight "Sun"
    {
        float inputs:angle = 1
        float inputs:intensity = %g
        bool inputs:normalize = 1
        float xformOp:rotateY = %g
        float xformOp:rotateX = %g
        uniform token[] xformOpOrder = ["xformOp:rotateY", "xformOp:rotateX"]
    }

""" % (intensity, yaw, pitch)


def rect_light(name, position, pitch, width, height, intensity, color=(1, 1, 1)):
    return """    def RectLight "%s"
    {
        float inputs:width = %g
        float inputs:height = %g
        float inputs:intensity = %g
        color3f inputs:color = %s
        double3 xformOp:translate = %s
        float xformOp:rotateX = %g
        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateX"]
    }

""" % (name, width, height, intensity, vec(color), vec(position), pitch)


BASIC_LOOKS = [
    preview("Ground", (0.45, 0.45, 0.45), 0.7),
    preview("Matte", (0.7, 0.25, 0.2), 0.9),
    preview("Glossy", (0.15, 0.3, 0.7), 0.25),
    preview("Metal", (0.95, 0.8, 0.5), 0.2, 1.0),
]
BASIC_NAMES = ["Matte", "Glossy", "Metal"]


def sphere_field(count, spacing, rings=24, segments=48, radius=0.8, materials=BASIC_NAMES):
    """count x count spheres on the ground, each its own mesh."""
    shape = sphere(rings, segments, radius)
    text = ""
    for j in range(count):
        for i in range(count):
            at = (spacing * (i - (count - 1) / 2), radius, spacing * (j - (count - 1) / 2))
            text += mesh(
                "Ball_%d_%d" % (i, j), *shape, material=materials[(i + 2 * j) % len(materials)], xform=translate(at), smooth=True
            )
    return text


# ---------------------------------------------------------------------------------------------
# Pictures


def write_png(path, width, height, rows, channels=3):
    """rows: height byte strings of width * channels bytes, the top row first."""
    raw = b"".join(b"\x00" + row for row in rows)

    def chunk(kind, data):
        body = kind + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)

    head = struct.pack(">IIBBBBB", width, height, 8, 2 if channels == 3 else 0, 0, 0, 0)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", head) + chunk(b"IDAT", zlib.compress(raw, 1)) + chunk(b"IEND", b""))


def weave(path, size, rng):
    """A coloured weave: bands of two colours over a third, different for every picture."""
    colours = [bytes(rng.randrange(30, 240) for _ in range(3)) for _ in range(4)]
    cell = rng.choice([16, 32, 64, 128])
    rows = []
    kinds = {}
    for y in range(size):
        key = (y // cell) % 4, (y % cell) < cell // 8
        if key not in kinds:
            band, edge = key
            row = bytearray()
            for x in range(0, size, cell):
                tile = colours[(x // cell + band) % 4]
                row += colours[3] * (cell // 8) + (colours[3] if edge else tile) * (cell - cell // 8)
            kinds[key] = bytes(row[: size * 3])
        rows.append(kinds[key])
    write_png(path, size, size, rows)


def heights(path, size):
    """Grey rolling hills with fine ripples, for displacement."""
    column = [math.sin(x * 2 * math.pi * 3 / size) for x in range(size)]
    fine = [math.sin(x * 2 * math.pi * 41 / size) for x in range(size)]
    rows = []
    for y in range(size):
        a, b = math.cos(y * 2 * math.pi * 2 / size), math.cos(y * 2 * math.pi * 37 / size)
        rows.append(bytes(int(127.5 + 90 * column[x] * a + 30 * fine[x] * b) for x in range(size)))
    write_png(path, size, size, rows, channels=1)


# ---------------------------------------------------------------------------------------------
# The scenes


def lights(scale, folder):
    """Light sampling: a thousand small coloured lights over a field of spheres."""
    side = max(2, round(32 * math.sqrt(scale)))
    rng = random.Random(1)
    text = header("%d sphere lights over a field of spheres: the light tree, light sampling and shadow rays." % (side * side))
    text += '\ndef Xform "World"\n{\n' + camera((0, 9, 24), -22, focal=30)
    text += ground(60) + sphere_field(12, 2.4)
    for j in range(side):
        for i in range(side):
            at = (28 * ((i + 0.5) / side - 0.5), 2.2 + rng.random(), 28 * ((j + 0.5) / side - 0.5))
            colour = [0.3 + 0.7 * rng.random() for _ in range(3)]
            text += """    def SphereLight "Light_%d_%d"
    {
        float inputs:radius = 0.04
        float inputs:intensity = %g
        color3f inputs:color = %s
        double3 xformOp:translate = %s
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }

""" % (i, j, 600.0 * 1024 / (side * side), vec(colour), vec(at))
    return text + looks(BASIC_LOOKS) + "}\n"


def instances(scale, folder):
    """Instancing: a quarter of a million instances of three small meshes, to the horizon."""
    side = max(4, round(500 * math.sqrt(scale)))
    rng = random.Random(2)
    positions, scales, protos = [], [], []
    for j in range(side):
        for i in range(side):
            s = 0.25 + 0.5 * rng.random()
            positions.append((1.6 * (i - side / 2) + rng.random(), s, 1.6 * (j - side / 2) + rng.random()))
            scales.append((s, s * (0.6 + 0.8 * rng.random()), s))
            protos.append(rng.randrange(3))
    rock = sphere(12, 24)
    rock = ([tuple(c * (0.8 + 0.4 * rng.random()) for c in p) for p in rock[0]],) + rock[1:]
    text = header("%d instances of three meshes: instance traversal, and geometry smaller than a pixel far away." % (side * side))
    text += '\ndef Xform "World"\n{\n' + camera((0, 14, 0.8 * side + 20), -12, focal=28)
    text += ground(4 * side) + dome(0.8) + sun()
    text += '    def PointInstancer "Field"\n    {\n'
    text += "        rel prototypes = [</World/Field/Prototypes/Ball>, </World/Field/Prototypes/Block>, </World/Field/Prototypes/Rock>]\n"
    text += "        int[] protoIndices = %s\n        point3f[] positions = %s\n        float3[] scales = %s\n\n" % (
        ints(protos),
        vecs(positions),
        vecs(scales),
    )
    text += '        def Scope "Prototypes"\n        {\n'
    protos_text = mesh("Ball", *sphere(16, 32), material="Glossy", smooth=True) + mesh("Block", *box(), material="Matte")
    protos_text += mesh("Rock", *rock, material="Metal")
    text += "".join("    " + line + "\n" if line else "\n" for line in protos_text.split("\n")[:-1])
    text += "        }\n    }\n\n"
    return text + looks(BASIC_LOOKS) + "}\n"


def displaced(scale, folder):
    """Dense geometry: a displaced subdivision surface of about two million triangles at refine level 4."""
    cells = max(4, round(64 * math.sqrt(scale)))
    textures = folder / "textures"
    textures.mkdir(exist_ok=True)
    heights(textures / "heights.png", 1024)
    text = header("A terrain of %d x %d subdivision faces, displaced by a picture: dense triangles (render with --refine 4)." % (cells, cells))
    text += '\ndef Xform "World"\n{\n' + camera((0, 7, 17), -24, focal=30)
    text += mesh("Terrain", *grid(cells, 30), material="Terrain", subdivision="catmullClark")
    ball = sphere(8, 16, 1.5)
    for i in range(5):
        text += mesh("Boulder%d" % i, *ball, material="Terrain", subdivision="catmullClark", xform=translate((5 * (i - 2), 2.2, -2 + 2 * (i % 2))))
    text += dome(0.5) + sun(4.0, -35.0, 60.0)
    terrain = """        def Material "Terrain"
        {
            token outputs:surface.connect = </World/Looks/Terrain/Surface.outputs:surface>
            token outputs:displacement.connect = </World/Looks/Terrain/Surface.outputs:displacement>

            def Shader "Surface"
            {
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:diffuseColor = (0.55, 0.5, 0.42)
                float inputs:roughness = 0.8
                float inputs:displacement.connect = </World/Looks/Terrain/Height.outputs:r>
                token outputs:surface
                token outputs:displacement
            }

            def Shader "St"
            {
                uniform token info:id = "UsdPrimvarReader_float2"
                string inputs:varname = "st"
                float2 outputs:result
            }

            def Shader "Height"
            {
                uniform token info:id = "UsdUVTexture"
                asset inputs:file = @textures/heights.png@
                token inputs:sourceColorSpace = "raw"
                float4 inputs:scale = (1.6, 1.6, 1.6, 1)
                float4 inputs:bias = (-0.5, -0.5, -0.5, 0)
                float2 inputs:st.connect = </World/Looks/Terrain/St.outputs:result>
                float outputs:r
            }
        }

"""
    return text + looks([terrain]) + "}\n"


def hair(scale, folder):
    """Hair: a ball of 150 000 curved fibres with the hair BSDF."""
    count = max(100, round(150000 * scale))
    rng = random.Random(4)
    points, counts = [], []
    for k in range(count):
        # Evenly over the sphere, then combed downwards as it grows.
        y = 1.0 - 2.0 * (k + 0.5) / count
        r = math.sqrt(max(0.0, 1.0 - y * y))
        theta = k * math.pi * (3.0 - math.sqrt(5.0))
        n = (r * math.cos(theta), y, r * math.sin(theta))
        length = 0.5 + 0.3 * rng.random()
        bend = (0.3 * (rng.random() - 0.5), -0.6, 0.3 * (rng.random() - 0.5))
        for c in range(-1, 5):  # the first and the last are Catmull-Rom's ends
            t = c / 3.0
            points.append(tuple(n[a] * (1.0 + length * t) + bend[a] * length * t * t for a in range(3)))
        counts.append(6)
    text = header("%d cubic curves with the Chiang hair BSDF: curve intersection and hair scattering." % count)
    text += '\ndef Xform "World"\n{\n' + camera((0, 0.3, 5.2), -3, focal=40)
    text += mesh("Ground", *grid(1, 30, -1.9), material="Ground")
    text += '    def BasisCurves "Fur" (\n        prepend apiSchemas = ["MaterialBindingAPI"]\n    )\n    {\n'
    text += '        uniform token type = "cubic"\n        uniform token basis = "catmullRom"\n        uniform token wrap = "nonperiodic"\n'
    text += "        int[] curveVertexCounts = %s\n        point3f[] points = %s\n" % (ints(counts), vecs(points))
    text += '        float[] widths = [0.006] (\n            interpolation = "constant"\n        )\n'
    text += "        rel material:binding = </World/Looks/Fur>\n    }\n\n"
    text += dome(0.4) + rect_light("Key", (3, 5, 3), -60, 3, 3, 40) + sun(2.0, -30.0, -50.0)
    fur = """        def Material "Fur"
        {
            token outputs:mtlx:surface.connect = </World/Looks/Fur/Surface.outputs:out>

            def Shader "Surface"
            {
                uniform token info:id = "ND_surface"
                token inputs:bsdf.connect = </World/Looks/Fur/Hair.outputs:out>
                token outputs:out
            }

            def Shader "Hair"
            {
                uniform token info:id = "ND_chiang_hair_bsdf"
                color3f inputs:tint_R = (1, 1, 1)
                color3f inputs:tint_TT = (1, 1, 1)
                color3f inputs:tint_TRT = (1, 1, 1)
                float inputs:ior = 1.55
                float2 inputs:roughness_R = (0.15, 0.3)
                float2 inputs:roughness_TT = (0.08, 0.3)
                float2 inputs:roughness_TRT = (0.3, 0.3)
                float inputs:cuticle_angle = 0.5
                vector3f inputs:absorption_coefficient = (0.4, 0.9, 2.2)
                token outputs:out
            }
        }

"""
    return text + looks([preview("Ground", (0.45, 0.45, 0.45), 0.7), fur]) + "}\n"


def motion(scale, folder):
    """Motion blur: every object turns or flies while the shutter is open."""
    side = max(2, round(12 * math.sqrt(scale)))
    rng = random.Random(5)
    text = header("%d meshes that turn and fly while the shutter is open: motion blur." % (side * side), frames=(1, 1))
    text += '\ndef Xform "World"\n{\n'
    text += camera((0, 8, 22), -20, focal=30, extra="        double shutter:open = -0.25\n        double shutter:close = 0.25\n")
    text += ground(60)
    ball, block = sphere(24, 48, 0.8), box()
    for j in range(side):
        for i in range(side):
            x, z = 2.4 * (i - (side - 1) / 2), 2.4 * (j - (side - 1) / 2)
            material = BASIC_NAMES[(i + 2 * j) % 3]
            if (i + j) % 2:
                turn = rng.uniform(20, 90)
                xform = "        double3 xformOp:translate = %s\n" % vec((x, 0.8, z))
                xform += "        float xformOp:rotateY.timeSamples = { 0: 0, 1: %g, 2: %g }\n" % (turn, 2 * turn)
                xform += "        float3 xformOp:scale = (0.7, 0.7, 0.7)\n"
                xform += '        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateY", "xformOp:scale"]\n'
                text += mesh("Block_%d_%d" % (i, j), *block, material=material, xform=xform)
            else:
                fly = rng.uniform(0.3, 1.5)
                xform = "        double3 xformOp:translate.timeSamples = { 0: %s, 1: %s, 2: %s }\n" % (
                    vec((x - fly, 0.8, z)),
                    vec((x, 0.8 + 0.3 * fly, z)),
                    vec((x + fly, 0.8, z)),
                )
                xform += '        uniform token[] xformOpOrder = ["xformOp:translate"]\n'
                text += mesh("Ball_%d_%d" % (i, j), *ball[:3], material=material, xform=xform, smooth=True)
    return text + dome(0.8) + sun() + looks(BASIC_LOOKS) + "}\n"


def glass(scale, folder):
    """Long paths: glass and rough glass spheres between area lights."""
    side = max(2, round(7 * math.sqrt(scale)))
    materials = [
        openpbr("Clear", ["float inputs:transmission_weight = 1", "float inputs:specular_roughness = 0", "float inputs:specular_ior = 1.5"]),
        openpbr(
            "Frosted",
            ["float inputs:transmission_weight = 1", "float inputs:specular_roughness = 0.25", "float inputs:specular_ior = 1.5"],
        ),
        openpbr(
            "Tinted",
            [
                "float inputs:transmission_weight = 1",
                "color3f inputs:transmission_color = (0.9, 0.4, 0.25)",
                "float inputs:transmission_depth = 0.8",
                "float inputs:specular_roughness = 0.02",
                "float inputs:specular_ior = 1.6",
            ],
        ),
        openpbr(
            "Coated",
            ["color3f inputs:base_color = (0.5, 0.05, 0.05)", "float inputs:base_metalness = 1", "float inputs:coat_weight = 1", "float inputs:specular_roughness = 0.3"],
        ),
        openpbr(
            "Checks",
            ["color3f inputs:base_color.connect = </World/Looks/Checks/Pattern.outputs:out>", "float inputs:specular_roughness = 0.4"],
            """
            def Shader "Pattern"
            {
                uniform token info:id = "ND_checkerboard_color3"
                color3f inputs:color1 = (0.8, 0.8, 0.8)
                color3f inputs:color2 = (0.15, 0.15, 0.15)
                float2 inputs:uvtiling = (30, 30)
                color3f outputs:out
            }
""",
        ),
    ]
    text = header("%d glass, frosted, tinted and coated spheres between area lights: long paths through transmission." % (side * side))
    text += '\ndef Xform "World"\n{\n' + camera((0, 6, 14), -24, focal=32)
    text += ground(40, "Checks") + sphere_field(side, 2.0, materials=["Clear", "Frosted", "Tinted", "Coated"])
    text += dome(0.3) + rect_light("Left", (-7, 7, 0), -90, 4, 4, 30, (1, 0.9, 0.8)) + rect_light("Right", (7, 6, 3), -90, 3, 3, 30, (0.8, 0.9, 1))
    return text + looks(materials) + "}\n"


def textures(scale, folder):
    """Texture lookups: 32 pictures of 2048 x 2048 on a field of spheres, colour and roughness from each."""
    count = max(2, round(32 * scale))
    size = 2048 if scale >= 1 else 512
    pictures = folder / "textures"
    pictures.mkdir(exist_ok=True)
    rng = random.Random(7)
    materials = [preview("Ground", (0.45, 0.45, 0.45), 0.7)]
    for k in range(count):
        weave(pictures / ("weave%02d.png" % k), size, rng)
        materials.append("""        def Material "Weave%02d"
        {
            token outputs:surface.connect = </World/Looks/Weave%02d/Surface.outputs:surface>

            def Shader "Surface"
            {
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:diffuseColor.connect = </World/Looks/Weave%02d/Color.outputs:rgb>
                float inputs:roughness.connect = </World/Looks/Weave%02d/Rough.outputs:g>
                token outputs:surface
            }

            def Shader "St"
            {
                uniform token info:id = "UsdPrimvarReader_float2"
                string inputs:varname = "st"
                float2 outputs:result
            }

            def Shader "Color"
            {
                uniform token info:id = "UsdUVTexture"
                asset inputs:file = @textures/weave%02d.png@
                token inputs:sourceColorSpace = "sRGB"
                token inputs:wrapS = "repeat"
                token inputs:wrapT = "repeat"
                float2 inputs:st.connect = </World/Looks/Weave%02d/St.outputs:result>
                float3 outputs:rgb
            }

            def Shader "Rough"
            {
                uniform token info:id = "UsdUVTexture"
                asset inputs:file = @textures/weave%02d.png@
                token inputs:sourceColorSpace = "raw"
                token inputs:wrapS = "repeat"
                token inputs:wrapT = "repeat"
                float2 inputs:st.connect = </World/Looks/Weave%02d/St.outputs:result>
                float outputs:g
            }
        }

""" % ((k,) * 6 + ((k + 5) % count, k)))
    names = ["Weave%02d" % k for k in range(count)]
    text = header("%d pictures of %d x %d as colour and roughness: texture lookups and their memory." % (count, size, size))
    text += '\ndef Xform "World"\n{\n' + camera((0, 8, 20), -22, focal=30)
    text += mesh("Ground", *grid(1, 60), material=names[0]) + sphere_field(10, 2.4, materials=names)
    return text + dome(0.8) + sun() + looks(materials) + "}\n"


def patterns(scale, folder):
    """Material programs: every surface runs a network of procedural noise."""
    side = max(2, round(8 * math.sqrt(scale)))

    def network(name, kind, frequency, extra=""):
        nodes = """
            def Shader "Pos"
            {
                uniform token info:id = "ND_position_vector3"
                string inputs:space = "object"
                float3 outputs:out
            }

            def Shader "Coord"
            {
                uniform token info:id = "ND_multiply_vector3FA"
                float3 inputs:in1.connect = <../Pos.outputs:out>
                float inputs:in2 = %g
                float3 outputs:out
            }

            def Shader "Raw"
            {
                uniform token info:id = "%s"
                float3 inputs:position.connect = <../Coord.outputs:out>
%s                color3f inputs:amplitude = (0.5, 0.5, 0.5)
                color3f outputs:out
            }

            def Shader "Color"
            {
                uniform token info:id = "ND_add_color3FA"
                color3f inputs:in1.connect = <../Raw.outputs:out>
                float inputs:in2 = 0.5
                color3f outputs:out
            }

            def Shader "Cells"
            {
                uniform token info:id = "ND_cellnoise3d_float"
                float3 inputs:position.connect = <../Coord.outputs:out>
                float outputs:out
            }
""" % (frequency, kind, extra)
        return openpbr(
            name,
            [
                "color3f inputs:base_color.connect = </World/Looks/%s/Color.outputs:out>" % name,
                "float inputs:specular_roughness.connect = </World/Looks/%s/Cells.outputs:out>" % name,
            ],
            nodes,
        )

    materials = [
        network("Noise", "ND_noise3d_color3", 4),
        network("Fractal4", "ND_fractal3d_color3", 3, "                int inputs:octaves = 4\n"),
        network("Fractal8", "ND_fractal3d_color3", 6, "                int inputs:octaves = 8\n"),
        network("Marble", "ND_fractal3d_color3", 1.5, "                int inputs:octaves = 6\n"),
    ]
    names = ["Noise", "Fractal4", "Fractal8", "Marble"]
    text = header("%d spheres and a floor whose materials are networks of procedural noise: the material interpreter." % (side * side))
    text += '\ndef Xform "World"\n{\n' + camera((0, 7, 16), -24, focal=32)
    text += ground(40, "Marble") + sphere_field(side, 2.2, materials=names)
    return text + dome(0.8) + sun() + rect_light("Fill", (-6, 6, 4), -90, 4, 4, 20) + looks(materials) + "}\n"


SCENES = {
    "lights": lights,
    "instances": instances,
    "displaced": displaced,
    "hair": hair,
    "motion": motion,
    "glass": glass,
    "textures": textures,
    "patterns": patterns,
}


def make(folder, names=None, scale=1.0, log=print):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    stamp = "%d %g" % (VERSION, scale)
    for name in names or SCENES:
        if name not in SCENES:
            raise SystemExit("there is no scene %s; there are %s" % (name, ", ".join(SCENES)))
        path, made = folder / (name + ".usda"), folder / (name + ".made")
        if path.exists() and made.exists() and made.read_text() == stamp:
            continue
        log("making %s" % path)
        path.write_text(SCENES[name](scale, folder))
        made.write_text(stamp)
    return folder


def main(argv):
    args = argv[1:]
    scale = 1.0
    if "--scale" in args:
        at = args.index("--scale")
        scale = float(args[at + 1])
        del args[at : at + 2]
    if not args or args[0].startswith("-"):
        raise SystemExit(__doc__)
    make(args[0], args[1:], scale)


if __name__ == "__main__":
    main(sys.argv)

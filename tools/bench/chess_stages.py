"""Writes the chess set stages of the benchmark from what an OpenUSD install with MaterialX has.

Usage: python3 tools/bench/chess_stages.py USD_ROOT OUT_DIR

The geometry (resources/Geometry/chess_set.glb, read through the install's glTF file format), its
textured materials and the dome's image are MaterialX's own, so the stages are written with the
install's paths in them, and not kept in the repository. Four stages, the same set and camera:

  chess_plain           three untextured OpenPBR materials
  chess_glass_metal     glass, metal and a coated board
  chess_textured        MaterialX's textured standard_surface materials, without subsurface
  chess_textured_sss    the same as MaterialX has them, king and queen with subsurface
"""

import math
import os
import re
import sys

PIECES = ["Bishop_B", "Bishop_W", "Castle_B", "Castle_W", "King_B", "King_W", "Knight_B", "Knight_W",
          "Queen_B", "Queen_W", "Chessboard", "Pawn_Top_W", "Pawn_Body_W", "Pawn_Top_B", "Pawn_Body_B"]
CAMERA = "/World/Camera"


def look_at(eye, target, up=(0.0, 1.0, 0.0)):
    def normalized(a):
        length = math.sqrt(sum(x * x for x in a))
        return [x / length for x in a]

    def cross(a, b):
        return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]

    z = normalized([eye[i] - target[i] for i in range(3)])
    x = normalized(cross(up, z))
    rows = [x + [0], cross(z, x) + [0], z + [0], list(eye) + [1]]
    return "( " + ", ".join("(" + ", ".join("%.8g" % v for v in row) + ")" for row in rows) + " )"


def open_pbr(name, inputs):
    body = "\n".join("                " + line for line in inputs)
    return f'''        def Material "{name}"
        {{
            token outputs:mtlx:surface.connect = </World/Looks/{name}/Surface.outputs:out>
            def Shader "Surface"
            {{
                uniform token info:id = "ND_open_pbr_surface_surfaceshader"
{body}
                token outputs:out
            }}
        }}'''


def stage(resources, looks, binding):
    overs = "\n".join(
        f'        over "{piece}"\n        {{\n            over "{piece}" (prepend apiSchemas = ["MaterialBindingAPI"])\n'
        f'            {{\n                rel material:binding = </World/Looks/{binding(piece)}>\n            }}\n        }}'
        for piece in PIECES)
    floor = open_pbr("Floor", ["color3f inputs:base_color = (0.45, 0.43, 0.40)", "float inputs:specular_roughness = 0.5"])
    return f'''#usda 1.0
(
    defaultPrim = "World"
    metersPerUnit = 1
    upAxis = "Y"
)

def Xform "World"
{{
    def Camera "Camera"
    {{
        float focalLength = 40
        float horizontalAperture = 36
        float verticalAperture = 20.25
        float2 clippingRange = (0.01, 100)
        matrix4d xformOp:transform = {look_at((0.42, 0.26, 0.52), (0.0, 0.03, 0.02))}
        uniform token[] xformOpOrder = ["xformOp:transform"]
    }}

    def DomeLight "Dome"
    {{
        asset inputs:texture:file = @{resources}/Lights/san_giuseppe_bridge.hdr@
        token inputs:texture:format = "latlong"
        float inputs:intensity = 1
    }}

    def Mesh "Floor" (prepend apiSchemas = ["MaterialBindingAPI"])
    {{
        int[] faceVertexCounts = [4]
        int[] faceVertexIndices = [0, 1, 2, 3]
        point3f[] points = [(-3, -0.0005, 3), (3, -0.0005, 3), (3, -0.0005, -3), (-3, -0.0005, -3)]
        normal3f[] normals = [(0, 1, 0), (0, 1, 0), (0, 1, 0), (0, 1, 0)] (interpolation = "vertex")
        uniform token subdivisionScheme = "none"
        rel material:binding = </World/Looks/Floor>
    }}

    def Xform "Chess" (
        references = @{resources}/Geometry/chess_set.glb@
    )
    {{
{overs}
    }}

    def Scope "Looks"
    {{
{floor}
{looks}
    }}
}}
'''


def write(usd_root, out_dir):
    """The stages as {name: (file, camera)}; none when the install lacks what they are made of."""
    resources = os.path.join(usd_root, "resources").replace("\\", "/")
    materials = resources + "/Materials/Examples/StandardSurface"
    needed = [resources + "/Geometry/chess_set.glb", resources + "/Lights/san_giuseppe_bridge.hdr",
              materials + "/standard_surface_chess_set.mtlx"]
    if not all(os.path.exists(path) for path in needed):
        return {}
    os.makedirs(out_dir, exist_ok=True)
    out_dir = os.path.abspath(out_dir).replace("\\", "/")

    # MaterialX's materials with their textures by full path, and without subsurface.
    with open(materials + "/standard_surface_chess_set.mtlx", encoding="utf-8") as source:
        text = source.read().replace('value="chess_set/', f'value="{materials}/chess_set/')
    # King and queen take their subsurface weight from a node graph, the other pieces have 0.
    text = re.sub(r'<input name="subsurface" type="float" [^>]*/>', '<input name="subsurface" type="float" value="0" />', text)
    with open(out_dir + "/chess_no_subsurface.mtlx", "w", encoding="utf-8", newline="\n") as target:
        target.write(text)

    def textured(mtlx):
        return "\n".join(
            f'        def Material "M_{piece}" (\n            references = @{mtlx}@</MaterialX/Materials/M_{piece}>\n'
            f'        )\n        {{\n        }}' for piece in PIECES)

    def by_colour(piece):
        return "Board" if piece == "Chessboard" else ("White" if piece.endswith("_W") else "Black")

    plain = "\n".join([
        open_pbr("White", ["color3f inputs:base_color = (0.85, 0.82, 0.75)", "float inputs:specular_roughness = 0.25"]),
        open_pbr("Black", ["color3f inputs:base_color = (0.04, 0.04, 0.05)", "float inputs:specular_roughness = 0.2"]),
        open_pbr("Board", ["color3f inputs:base_color = (0.35, 0.22, 0.12)", "float inputs:specular_roughness = 0.35"]),
    ])
    glass_metal = "\n".join([
        open_pbr("White", ["color3f inputs:base_color = (1, 1, 1)", "float inputs:transmission_weight = 1",
                           "float inputs:specular_roughness = 0.02", "float inputs:specular_ior = 1.5"]),
        open_pbr("Black", ["color3f inputs:base_color = (0.95, 0.75, 0.35)", "float inputs:base_metalness = 1",
                           "float inputs:specular_roughness = 0.18"]),
        open_pbr("Board", ["color3f inputs:base_color = (0.30, 0.05, 0.04)", "float inputs:specular_roughness = 0.3",
                           "float inputs:coat_weight = 1", "float inputs:coat_roughness = 0.03"]),
    ])
    stages = {
        "chess_plain": stage(resources, plain, by_colour),
        "chess_glass_metal": stage(resources, glass_metal, by_colour),
        "chess_textured": stage(resources, textured(out_dir + "/chess_no_subsurface.mtlx"), lambda piece: "M_" + piece),
        "chess_textured_sss": stage(resources, textured(materials + "/standard_surface_chess_set.mtlx"),
                                    lambda piece: "M_" + piece),
    }
    written = {}
    for name, text in stages.items():
        path = f"{out_dir}/{name}.usda"
        with open(path, "w", encoding="utf-8", newline="\n") as target:
            target.write(text)
        written[name] = (path, CAMERA)
    return written


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(2)
    made = write(sys.argv[1], sys.argv[2])
    print("\n".join(path for path, _ in made.values()) if made else f"{sys.argv[1]} has no MaterialX chess set")
    sys.exit(0 if made else 1)

"""Writes m2_patterns.usda: MaterialX patterns as emission on quads, for comparison with Storm,
which runs MaterialX's own GLSL.

Usage: python3 make_patterns.py [output file]
"""

import sys
from pathlib import Path

POSITION = """
            def Shader "Pos"
            {{
                uniform token info:id = "ND_position_vector3"
                string inputs:space = "object"
                float3 outputs:out
            }}
            def Shader "Coord"
            {{
                uniform token info:id = "ND_multiply_vector3FA"
                float3 inputs:in1.connect = <../Pos.outputs:out>
                float inputs:in2 = {scale}
                float3 outputs:out
            }}"""

TEXCOORD = """
            def Shader "St"
            {{
                uniform token info:id = "ND_texcoord_vector2"
                float2 outputs:out
            }}
            def Shader "Coord"
            {{
                uniform token info:id = "ND_multiply_vector2FA"
                float2 inputs:in1.connect = <../St.outputs:out>
                float inputs:in2 = {scale}
                float2 outputs:out
            }}"""

# name, coordinate block, pattern node id, its output type, extra inputs, pattern from the
# raw output to colour (None: the output is a colour already).
PATTERNS = [
    ("Noise3d", POSITION.format(scale=3), "ND_noise3d_color3", "color3f",
     ["position", "color3f inputs:amplitude = (0.5, 0.5, 0.5)", "float inputs:pivot = 0.5"], None),
    ("Fractal3d", POSITION.format(scale=2), "ND_fractal3d_color3", "color3f",
     ["position", "int inputs:octaves = 4", "color3f inputs:amplitude = (0.5, 0.5, 0.5)"],
     ("ND_add_color3FA", "color3f", "float inputs:in2 = 0.5")),
    ("Cell", POSITION.format(scale=4), "ND_cellnoise3d_float", "float", ["position"],
     ("ND_convert_float_color3", "float", None)),
    ("Worley", TEXCOORD.format(scale=5), "ND_worleynoise2d_vector3", "vector3f",
     ["texcoord", "float inputs:jitter = 0.8"], ("ND_convert_vector3_color3", "vector3f", None)),
    ("Noise2d", TEXCOORD.format(scale=6), "ND_noise2d_vector3", "vector3f",
     ["texcoord", "vector3f inputs:amplitude = (0.5, 0.5, 0.5)", "float inputs:pivot = 0.5"],
     ("ND_convert_vector3_color3", "vector3f", None)),
    ("Rotate", POSITION.format(scale=1), "ND_rotate3d_vector3", "vector3f",
     ["in", "float inputs:amount = 60", "vector3f inputs:axis = (0, 0, 1)"],
     ("ND_convert_vector3_color3", "vector3f", None)),
]


def material(name, coord, node, out_type, inputs, convert):
    coord_name, *extra = inputs
    coord_type = "float2" if "texcoord" in coord_name else "float3"
    lines = [f'        def Material "{name}"', "        {",
             f"            token outputs:mtlx:surface.connect = </World/Looks/{name}/Surface.outputs:out>",
             "", '            def Shader "Surface"', "            {",
             '                uniform token info:id = "ND_open_pbr_surface_surfaceshader"',
             "                float inputs:base_weight = 0",
             "                float inputs:specular_weight = 0",
             "                float inputs:emission_luminance = 1",
             f"                color3f inputs:emission_color.connect = </World/Looks/{name}/Color.outputs:out>",
             "                token outputs:out", "            }"]
    lines.append(coord)
    pattern = "Color" if convert is None else "Raw"
    lines += [f'            def Shader "{pattern}"', "            {",
              f'                uniform token info:id = "{node}"',
              f"                {coord_type} inputs:{coord_name}.connect = <../Coord.outputs:out>"]
    lines += [f"                {e}" for e in extra]
    lines += [f"                {out_type} outputs:out", "            }"]
    if convert is not None:
        conv_node, in_type, extra_input = convert
        lines += ['            def Shader "Color"', "            {",
                  f'                uniform token info:id = "{conv_node}"',
                  f"                {in_type} inputs:{'in1' if extra_input else 'in'}.connect = <../Raw.outputs:out>"]
        if extra_input:
            lines.append(f"                {extra_input}")
        lines += ["                color3f outputs:out", "            }"]
    lines.append("        }")
    return "\n".join(lines)


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "m2_patterns.usda"
    text = ['#usda 1.0', '(', '    defaultPrim = "World"', '    metersPerUnit = 1', '    upAxis = "Y"', ')', '',
            '# Written by make_patterns.py. MaterialX patterns as emission on quads, for comparison with',
            "# Storm, which runs MaterialX's own GLSL. Top row: " + ", ".join(p[0] for p in PATTERNS[:3]) + ";",
            "# bottom row: " + ", ".join(p[0] for p in PATTERNS[3:]) + ". No lights; base and specular off.",
            '', 'def Xform "World"', '{', '    def Camera "Camera"', '    {', '        float focalLength = 50',
            '        float horizontalAperture = 36', '        float verticalAperture = 24',
            '        float3 xformOp:translate = (0, 0, 16)', '        uniform token[] xformOpOrder = ["xformOp:translate"]',
            '    }']
    for i, p in enumerate(PATTERNS):
        cx = -3.3 + (i % 3) * 3.3
        cy = 1.65 - (i // 3) * 3.3
        text += ['', f'    def Mesh "{p[0]}Quad" (', '        prepend apiSchemas = ["MaterialBindingAPI"]', '    )', '    {',
                 '        int[] faceVertexCounts = [4]', '        int[] faceVertexIndices = [0, 1, 2, 3]',
                 '        point3f[] points = [(-1.5, -1.5, 0), (1.5, -1.5, 0), (1.5, 1.5, 0), (-1.5, 1.5, 0)]',
                 '        texCoord2f[] primvars:st = [(0, 0), (1, 0), (1, 1), (0, 1)] (',
                 '            interpolation = "vertex"', '        )', '        uniform token subdivisionScheme = "none"',
                 f'        double3 xformOp:translate = ({cx:.2f}, {cy:.2f}, 0)',
                 '        uniform token[] xformOpOrder = ["xformOp:translate"]',
                 f'        rel material:binding = </World/Looks/{p[0]}>', '    }']
    text += ['', '    def Scope "Looks"', '    {']
    text += [material(*p) for p in PATTERNS]
    text += ['    }', '}', '']
    out.write_text("\n".join(text))


if __name__ == "__main__":
    main()

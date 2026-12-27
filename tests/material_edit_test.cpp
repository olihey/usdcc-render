// Materials with programs that change while they render, on the backend of UCR_BACKEND against the CPU,
// which interprets them: other values, other nodes, a texture, a coat, no program, and more programs than
// OptiX compiles (device/optix/material_programs.h). A wall of quads, each with a material of its own that
// emits what its program says.
//
// Usage: material_edit_test <tests/scenes/textures>
#include "viewport.h"

#include <pxr/usd/sdf/layer.h>

#include <set>
#include <sstream>

namespace {

std::string gTextures;

struct Wall
{
    int count = 12;
    int first = 0;           // the program of the first quad
    float amplitude = 0.5f;  // a value in each
    int textured = 0;        // this many of the first quads read an image too
    float coat = 0.0f;
    int plain = 0;  // and this many of the last have no program

    std::string text() const
    {
        const int side = int(std::ceil(std::sqrt(double(count))));
        const double size = 4.0 / side;
        std::ostringstream o;
        o << "#usda 1.0\ndef Xform \"World\"\n{\n";
        for (int i = 0; i < count; ++i)
        {
            const double x = (i % side) * size - 2.0, y = (i / side) * size - 2.0;
            o << "def Mesh \"Q" << i << "\" (\nprepend apiSchemas = [\"MaterialBindingAPI\"]\n)\n{\n"
              << "int[] faceVertexCounts = [4]\nint[] faceVertexIndices = [0, 1, 2, 3]\nfloat3[] points = [(" << x
              << ", " << y << ", 0), (" << x + size << ", " << y << ", 0), (" << x + size << ", " << y + size
              << ", 0), (" << x << ", " << y + size
              << ", 0)]\ntexCoord2f[] primvars:st = [(0, 0), (1, 0), (1, 1), (0, 1)] (\n"
              << "interpolation = \"vertex\"\n)\nuniform token subdivisionScheme = \"none\"\n"
              << "rel material:binding = </World/M" << i << ">\n}\n";
            material(o, i);
        }
        o << "}\n";
        return o.str();
    }

private:
    void material(std::ostringstream& o, int i) const
    {
        const bool program = i < count - plain;
        const std::string path = "/World/M" + std::to_string(i);
        o << "def Material \"M" << i << "\"\n{\ntoken outputs:mtlx:surface.connect = <" << path
          << "/S.outputs:out>\ndef Shader \"S\"\n{\nuniform token info:id = \"ND_open_pbr_surface_surfaceshader\"\n"
          << "float inputs:base_weight = 0\nfloat inputs:specular_weight = 0\nfloat inputs:emission_luminance = 1\n"
          << "float inputs:coat_weight = " << coat << "\n";
        if (program)
            o << "color3f inputs:emission_color.connect = <" << path << "/C7.outputs:out>\n";
        else
            o << "color3f inputs:emission_color = (0.2, 0.5, 0.8)\n";
        o << "token outputs:out\n}\n";
        if (program)
        {
            // Which node each step is, from the bits of the program's number.
            const int bits = first + i;
            const auto shader = [&](const std::string& name, const char* id, const std::string& inputs) {
                o << "def Shader \"" << name << "\"\n{\nuniform token info:id = \"" << id << "\"\n" << inputs << "}\n";
            };
            const auto from = [&](const std::string& name) { return " = <" + path + "/" + name + ".outputs:out>\n"; };
            shader("P", "ND_position_vector3", "string inputs:space = \"object\"\nfloat3 outputs:out\n");
            std::ostringstream amount;
            amount << "color3f inputs:amplitude = (" << amplitude << ", 0.4, 0.3)\ncolor3f outputs:out\n";
            shader("N", (bits & 1) != 0 ? "ND_fractal3d_color3" : "ND_noise3d_color3",
                   "float3 inputs:position.connect" + from("P") + amount.str());
            std::string last = "N";
            for (int k = 1; k < 8; ++k)
            {
                const std::string name = "C" + std::to_string(k);
                const bool image = k == 1 && i < textured;
                if (image)
                {
                    shader("T", "ND_texcoord_vector2", "float2 outputs:out\n");
                    shader("I", "ND_image_color3",
                           "asset inputs:file = @" + gTextures + "/grid.png@\nfloat2 inputs:texcoord.connect" +
                               from("T") + "color3f outputs:out\n");
                }
                shader(name, ((bits >> k) & 1) != 0 ? "ND_multiply_color3" : "ND_add_color3",
                       "color3f inputs:in1.connect" + from(last) +
                           (image ? "color3f inputs:in2.connect" + from("I")
                                  : "color3f inputs:in2 = (0." + std::to_string(k) + ", 0.6, 0.9)\n") +
                           "color3f outputs:out\n");
                last = name;
            }
        }
        o << "}\n";
    }
};

void compare(const SdfLayerRefPtr& layer, const Wall& wall, Viewport& test, Viewport& reference, const char* what,
             Image* before)
{
    check(layer->ImportFromString(wall.text()), std::string(what) + ": the layer reads");
    const Image a = test.at(0).at("color"), b = reference.at(0).at("color");
    // Which pixels are apart by more than what a texture's hardware rounds, and by how much they are.
    size_t apart = 0, lit = 0;
    for (size_t i = 0; i < a.size(); i += 4)
    {
        double d = 0.0, value = 0.0;
        for (size_t c = 0; c < 3; ++c)
        {
            d = std::max(d, std::abs(double(a[i + c]) - double(b[i + c])));
            value = std::max(value, std::abs(double(b[i + c])));
        }
        lit += value > 0.0;
        apart += !(d <= 0.01 * (1.0 + value));
    }
    char text[160];
    std::snprintf(text, sizeof(text), "%s: %zu of %zu pixels apart, %zu lit", what, apart, a.size() / 4, lit);
    // On the edges between quads rounding decides which one a ray hits.
    check(a.size() == b.size() && lit > a.size() / 8 && apart * 200 <= a.size() / 4, text);
    check(before->empty() || most(b, *before) > 0.01, std::string(what) + ": it is another image");
    *before = b;
}

}  // namespace

int main(int argc, char** argv)
{
    if (argc != 2)
    {
        std::fprintf(stderr, "usage: material_edit_test <tests/scenes/textures>\n");
        return 2;
    }
    gTextures = argv[1];
    std::replace(gTextures.begin(), gTextures.end(), '\\', '/');

    const SdfLayerRefPtr layer = SdfLayer::CreateAnonymous(".usda");
    Wall wall;
    layer->ImportFromString(wall.text());
    const UsdStageRefPtr stage = UsdStage::CreateInMemory();
    stage->GetRootLayer()->InsertSubLayerPath(layer->GetIdentifier());
    const GfVec3d eye(0, 0.001, 5.5);
    Viewport test(stage, eye, 16), reference(stage, eye, 16);
    reference.set("ucr:backend", VtValue(std::string("cpu")));

    Image before;
    const auto step = [&](const char* what) { compare(layer, wall, test, reference, what, &before); };
    step("programs");
    wall.amplitude = 0.9f;
    step("another value");
    wall.first = 1;
    step("one program more, one less");
    wall.first = 40;
    step("other programs");
    wall.textured = 5;
    step("textures");
    wall.textured = 2;
    step("fewer textures");
    wall.coat = 0.7f;
    step("a coat");
    wall.first = 90;
    step("other programs with a coat");
    wall.plain = 11;
    step("one program left");
    wall.plain = 12;
    step("no programs");
    wall = Wall{};
    wall.count = 200;
    step("more programs than are compiled");
    wall.coat = 0.7f;
    step("with a coat");
    std::printf("%s\n", failures == 0 ? "all passed" : "FAILURES");
    return failures == 0 ? 0 : 1;
}

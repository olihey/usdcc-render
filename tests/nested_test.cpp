// Nested dielectrics (docs/ARCHITECTURE.md §7.2): boxes of glass that overlap, with a priority each, seen
// straight through against a light behind them. Where two overlap only the one of the higher priority is
// there, so the camera's ray meets a row of layers, each with an index of refraction and a colour it takes
// out of light. What gets through those, reflections between their faces and all, is worked out here in
// double precision by a walk along the one line, which shares nothing with the renderer's:
//  - what a surface reflects is by the indices on both of its sides, not by its own against a vacuum;
//  - a surface inside something of a higher priority is no surface, and no bounce of the path's;
//  - a path that leaves one thing is in what it was in before, and its light fades by that again;
//  - the priority is read from our primvar, RenderMan's and Karma's, which counts the other way, and from
//    the input Karma has on a material's MaterialX surface, which a primvar goes before.
#include "viewport.h"

#include <pxr/usd/usdLux/sphereLight.h>
#include <pxr/usd/usdShade/material.h>
#include <pxr/usd/usdShade/materialBindingAPI.h>
#include <pxr/usd/usdShade/shader.h>

#include "platform.h"

namespace {

const GfVec3d kEye(0, 0, 12);
// The pixels compared are those within so many of the image's middle: many, of few samples each, as all
// of them see the same, and the CPU backend renders the others too.
constexpr int kHalf = 32;
constexpr int kSamples = 64;
constexpr double kSlope = 0.02;  // of the camera's rays at the image's edge: all but straight on
constexpr double kFront = 4.0;   // where depth 0 is on the camera's axis
constexpr double kRadiance = 1.0;

// Where a priority is said.
enum class Says { None, Ours, RenderMan, Karma, KarmaMaterial };

// A box across the camera's axis, from one depth to another.
struct Box
{
    double from, to;
    double ior;
    GfVec3d extinction;
    Says says;
    int priority;
    int materialPriority = -1;  // Karma's on the material as well, when not negative
};

// What the camera's ray is in over some length.
struct Layer
{
    double length, ior;
    GfVec3d extinction;
};

// What of the light behind the layers comes out of their front in one colour, by paths of no more than
// so many events, each a surface between two layers that sends the path on or back.
double through(const std::vector<Layer>& layers, int events, int colour)
{
    const int count = int(layers.size());
    const auto ior = [&](int k) { return k < 0 || k >= count ? 1.0 : layers[size_t(k)].ior; };
    const auto kept = [&](int k) { return std::exp(-layers[size_t(k)].extinction[colour] * layers[size_t(k)].length); };
    // A path at surface i, which has layer i - 1 before it and layer i behind, going back or to the front.
    std::function<double(int, bool, double, int)> walk = [&](int i, bool back, double weight, int left) {
        if (left == 0 || weight < 1e-9)
            return 0.0;
        const double a = ior(i - 1), b = ior(i);
        const double reflected = (a - b) * (a - b) / ((a + b) * (a + b));
        double sum = 0.0;
        // Into layer i, or out of the back.
        const double toBack = weight * (back ? 1.0 - reflected : reflected);
        if (i == count)
            sum += back ? toBack : 0.0;
        else
            sum += walk(i + 1, true, toBack * kept(i), left - 1);
        // Into layer i - 1, or out of the front, where there is no light.
        const double toFront = weight * (back ? reflected : 1.0 - reflected);
        if (i > 0)
            sum += walk(i - 1, false, toFront * kept(i - 1), left - 1);
        return sum;
    };
    return walk(0, true, kRadiance, events);
}

UsdStageRefPtr scene(const std::vector<Box>& boxes)
{
    UsdStageRefPtr stage = UsdStage::CreateInMemory();
    UsdLuxSphereLight light = UsdLuxSphereLight::Define(stage, SdfPath("/Light"));
    light.CreateRadiusAttr().Set(4.0f);
    light.CreateIntensityAttr().Set(float(kRadiance));
    light.AddTranslateOp().Set(GfVec3d(0, 0, -30));
    for (size_t b = 0; b < boxes.size(); ++b)
    {
        const Box& box = boxes[b];
        const std::string name = "Box" + std::to_string(b);
        UsdGeomMesh mesh = UsdGeomMesh::Define(stage, SdfPath("/" + name));
        // No two with sides in one plane.
        const float half = 1.0f - 0.1f * float(b);
        VtVec3fArray points;
        for (int i = 0; i < 8; ++i)
            points.push_back(GfVec3f(i & 1 ? half : -half, i & 2 ? half : -half,
                                     float(kFront - (i & 4 ? box.from : box.to))));
        mesh.CreatePointsAttr().Set(points);
        mesh.CreateFaceVertexCountsAttr().Set(VtIntArray(6, 4));
        mesh.CreateFaceVertexIndicesAttr().Set(
            VtIntArray{4, 5, 7, 6, 1, 0, 2, 3, 5, 1, 3, 7, 0, 4, 6, 2, 6, 7, 3, 2, 0, 1, 5, 4});
        mesh.CreateSubdivisionSchemeAttr().Set(UsdGeomTokens->none);
        const char* primvar = box.says == Says::Ours        ? "ucr:dielectricPriority"
                              : box.says == Says::RenderMan ? "ri:attributes:trace:intersectpriority"
                                                            : "karma:object:dielectricpriority";
        if (box.says != Says::None && box.says != Says::KarmaMaterial)
            UsdGeomPrimvarsAPI(mesh.GetPrim())
                .CreatePrimvar(TfToken(primvar), SdfValueTypeNames->Int, UsdGeomTokens->constant)
                .Set(box.priority);

        UsdShadeMaterial material = UsdShadeMaterial::Define(stage, SdfPath("/" + name + "Material"));
        UsdShadeShader surface = UsdShadeShader::Define(stage, SdfPath("/" + name + "Material/Surface"));
        surface.CreateIdAttr().Set(TfToken("ND_open_pbr_surface_surfaceshader"));
        const auto number = [&](const char* input, double v) {
            surface.CreateInput(TfToken(input), SdfValueTypeNames->Float).Set(float(v));
        };
        // As Houdini writes what its Karma Material Properties say: an input of the surface, which is no
        // input of OpenPBR's.
        if (box.says == Says::KarmaMaterial || box.materialPriority >= 0)
            surface.CreateInput(TfToken("karma:dielectricpriority"), SdfValueTypeNames->Int)
                .Set(box.says == Says::KarmaMaterial ? box.priority : box.materialPriority);
        number("specular_roughness", 0.0);
        number("specular_ior", box.ior);
        number("transmission_weight", 1.0);
        const bool clear = box.extinction == GfVec3d(0.0);
        number("transmission_depth", clear ? 0.0 : 1.0);
        surface.CreateInput(TfToken("transmission_color"), SdfValueTypeNames->Color3f)
            .Set(GfVec3f(float(std::exp(-box.extinction[0])), float(std::exp(-box.extinction[1])),
                         float(std::exp(-box.extinction[2]))));
        material.CreateSurfaceOutput(TfToken("mtlx"))
            .ConnectToSource(surface.CreateOutput(TfToken("out"), SdfValueTypeNames->Token));
        UsdShadeMaterialBindingAPI::Apply(mesh.GetPrim()).Bind(material);
    }
    return stage;
}

void compare(const std::string& what, const std::vector<Box>& boxes, const std::vector<Layer>& layers, int bounces,
             double tolerance = 0.005)
{
    const UsdStageRefPtr stage = scene(boxes);
    Viewport viewport(stage, kEye, kSamples);
    UsdGeomCamera camera(stage->GetPrimAtPath(SdfPath("/Camera")));
    camera.CreateFocalLengthAttr().Set(50.0f);
    camera.CreateHorizontalApertureAttr().Set(float(100.0 * kSlope));
    camera.CreateVerticalApertureAttr().Set(float(100.0 * kSlope));
    viewport.set("ucr:maxBounces", VtValue(bounces));
    viewport.set("ucr:clampIndirect", VtValue(0.0f));
    const Image image = viewport.at(0)["color"];
    GfVec3d found(0.0), wanted(0.0);
    for (int y = kSize / 2 - kHalf; y < kSize / 2 + kHalf; ++y)
        for (int x = kSize / 2 - kHalf; x < kSize / 2 + kHalf; ++x)
            for (int c = 0; c < 3; ++c)
                found[c] += image[size_t(y * kSize + x) * 4 + c] / double(4 * kHalf * kHalf);
    bool ok = true;
    for (int c = 0; c < 3; ++c)
    {
        wanted[c] = through(layers, bounces, c);
        ok = ok && std::abs(found[c] - wanted[c]) <= tolerance;
    }
    char text[240];
    std::snprintf(text, sizeof(text), "%s, %d bounces: %.4f %.4f %.4f, by the walk %.4f %.4f %.4f", what.c_str(), bounces,
                  found[0], found[1], found[2], wanted[0], wanted[1], wanted[2]);
    check(ok, text);
}

}  // namespace

int main()
{
    ucrSetEnv("UCR_VERBOSE", "1");  // before the renderer first asks
    const GfVec3d clear(0.0), tea(0.30, 0.20, 0.10), blue(0.05, 0.15, 0.40);
    constexpr double glass = 1.5, water = 1.33, flint = 2.0, ice = 1.31;

    // Water whose mesh reaches into the glass around it: the glass is there, to its own back.
    const std::vector<Layer> glassFirst = {{3.0, glass, clear}, {2.0, water, tea}};
    compare("water under glass, by our primvar",
            {{0, 3, glass, clear, Says::Ours, 2}, {2, 5, water, tea, Says::Ours, 1}}, glassFirst, 12);
    // Three surfaces, and no more bounces than those: the water's front in the glass is none.
    compare("the same, with a bounce for each surface that is there",
            {{0, 3, glass, clear, Says::Ours, 2}, {2, 5, water, tea, Says::Ours, 1}}, glassFirst, 3);
    compare("by RenderMan's", {{0, 3, glass, clear, Says::RenderMan, 2}, {2, 5, water, tea, Says::RenderMan, 1}},
            glassFirst, 12);
    // Karma's 0 is what wins over all, and what a prim that says none has.
    compare("by Karma's, which counts down", {{0, 3, glass, clear, Says::Karma, 0}, {2, 5, water, tea, Says::Karma, 1}},
            glassFirst, 12);
    compare("by Karma's, the glass saying none", {{0, 3, glass, clear, Says::None, 0}, {2, 5, water, tea, Says::Karma, 1}},
            glassFirst, 12);
    compare("by Karma's on the materials",
            {{0, 3, glass, clear, Says::KarmaMaterial, 0}, {2, 5, water, tea, Says::KarmaMaterial, 1}}, glassFirst, 12);
    // The materials say the water wins, the prims that the glass does.
    compare("by primvars, which go before the materials'",
            {{0, 3, glass, clear, Says::Karma, 0, 1}, {2, 5, water, tea, Says::Karma, 1, 0}}, glassFirst, 12);
    // The other way about, the water is there to its own front.
    compare("the water before the glass",
            {{0, 3, glass, clear, Says::Ours, 1}, {2, 5, water, tea, Says::Ours, 2}},
            {{2.0, glass, clear}, {3.0, water, tea}}, 12);
    // The lower one first on the ray: its back is inside the other.
    compare("water in front, reaching into glass behind",
            {{0, 3, water, tea, Says::Ours, 1}, {2, 5, flint, blue, Says::Ours, 2}},
            {{2.0, water, tea}, {3.0, flint, blue}}, 12);
    // What a surface reflects is by both sides: flint against water is not flint against air.
    compare("flint glass under water", {{0, 2, water, clear, Says::Ours, 1}, {1, 4, flint, clear, Says::Ours, 2}},
            {{1.0, water, clear}, {3.0, flint, clear}}, 12);

    // One thing wholly in another. Of a higher priority it is there, and past it the path is in the
    // outer one again.
    const std::vector<Layer> iceInWater = {{2.0, water, tea}, {2.0, ice, blue}, {2.0, water, tea}};
    compare("ice in water", {{0, 6, water, tea, Says::Ours, 1}, {2, 4, ice, blue, Says::Ours, 2}}, iceInWater, 12);
    // Of the same priority too: the one entered last.
    compare("ice in water of its priority", {{0, 6, water, tea, Says::Ours, 1}, {2, 4, ice, blue, Says::Ours, 1}},
            iceInWater, 12);
    compare("ice in water, neither saying a priority but a third",
            {{0, 6, water, tea, Says::None, 0}, {2, 4, ice, blue, Says::None, 0}, {7, 8, glass, clear, Says::Ours, 0}},
            {{2.0, water, tea}, {2.0, ice, blue}, {2.0, water, tea}, {1.0, 1.0, clear}, {1.0, glass, clear}}, 12);
    // Of a lower one it is not there at all.
    compare("ice below the water it is in", {{0, 6, water, tea, Says::Ours, 2}, {2, 4, ice, blue, Says::Ours, 1}},
            {{6.0, water, tea}}, 12);
    compare("the same, with a bounce for each surface that is there",
            {{0, 6, water, tea, Says::Ours, 2}, {2, 4, ice, blue, Says::Ours, 1}}, {{6.0, water, tea}}, 2);

    // Three at once: glass, the water that reaches into it, and ice in the water.
    compare("glass, water and ice",
            {{0, 4, glass, clear, Says::Ours, 3}, {3, 8, water, tea, Says::Ours, 1}, {5, 7, ice, blue, Says::Ours, 2}},
            {{4.0, glass, clear}, {1.0, water, tea}, {2.0, ice, blue}, {1.0, water, tea}}, 12);
    // And all three in one place: the ice reaches through the water into the glass.
    compare("ice through water into glass",
            {{0, 4, glass, clear, Says::Ours, 3}, {2, 8, water, tea, Says::Ours, 1}, {3, 6, ice, blue, Says::Ours, 2}},
            {{4.0, glass, clear}, {2.0, ice, blue}, {2.0, water, tea}}, 12);
    std::printf("%d failures\n", failures);
    return failures == 0 ? 0 : 1;
}

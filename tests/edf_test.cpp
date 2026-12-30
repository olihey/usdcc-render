// MaterialX's directional emission, rendered: conical_edf, generalized_schlick_edf and measured_edf seen at
// angles, against what they come to by hand, and the light of a measured one on a wall.
#include "viewport.h"

#include <pxr/usd/sdf/assetPath.h>
#include <pxr/usd/usdLux/domeLight.h>
#include <pxr/usd/usdShade/material.h>
#include <pxr/usd/usdShade/materialBindingAPI.h>
#include <pxr/usd/usdShade/shader.h>

#include <fstream>

namespace {

constexpr double kPi = 3.14159265358979323846;

using Inputs = std::vector<std::pair<const char*, VtValue>>;

// A wall at the origin that faces +Z and is an ND_surface of one EDF, over a uniform one where it has a base.
UsdStageRefPtr emitter(const char* id, const Inputs& inputs)
{
    UsdStageRefPtr stage = UsdStage::CreateInMemory();
    UsdLuxDomeLight::Define(stage, SdfPath("/Dome")).CreateIntensityAttr().Set(1e-6f);  // or there is a default light
    UsdGeomMesh mesh = UsdGeomMesh::Define(stage, SdfPath("/Wall"));
    mesh.CreatePointsAttr().Set(VtVec3fArray{{-2, -2, 0}, {2, -2, 0}, {2, 2, 0}, {-2, 2, 0}});
    mesh.CreateFaceVertexCountsAttr().Set(VtIntArray{4});
    mesh.CreateFaceVertexIndicesAttr().Set(VtIntArray{0, 1, 2, 3});
    mesh.CreateSubdivisionSchemeAttr().Set(UsdGeomTokens->none);
    UsdGeomPrimvarsAPI(mesh)
        .CreatePrimvar(TfToken("st"), SdfValueTypeNames->TexCoord2fArray, UsdGeomTokens->vertex)
        .Set(VtVec2fArray{{0, 0}, {1, 0}, {1, 1}, {0, 1}});

    UsdShadeMaterial material = UsdShadeMaterial::Define(stage, SdfPath("/Mat"));
    UsdShadeShader edf = UsdShadeShader::Define(stage, SdfPath("/Mat/Edf"));
    edf.CreateIdAttr().Set(TfToken(id));
    for (const auto& [name, value] : inputs)
        edf.CreateInput(TfToken(name), value.IsHolding<float>()          ? SdfValueTypeNames->Float
                                       : value.IsHolding<SdfAssetPath>() ? SdfValueTypeNames->Asset
                                                                         : SdfValueTypeNames->Color3f)
            .Set(value);
    if (std::string(id) == "ND_generalized_schlick_edf")
    {
        UsdShadeShader base = UsdShadeShader::Define(stage, SdfPath("/Mat/Base"));
        base.CreateIdAttr().Set(TfToken("ND_uniform_edf"));
        base.CreateInput(TfToken("color"), SdfValueTypeNames->Color3f).Set(GfVec3f(2.0f, 1.0f, 0.5f));
        edf.CreateInput(TfToken("base"), SdfValueTypeNames->Token).ConnectToSource(base.ConnectableAPI(), TfToken("out"));
    }
    UsdShadeShader surface = UsdShadeShader::Define(stage, SdfPath("/Mat/Surface"));
    surface.CreateIdAttr().Set(TfToken("ND_surface"));
    surface.CreateInput(TfToken("edf"), SdfValueTypeNames->Token).ConnectToSource(edf.ConnectableAPI(), TfToken("out"));
    material.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(), TfToken("out"));
    UsdShadeMaterialBindingAPI::Apply(mesh.GetPrim()).Bind(material);
    return stage;
}

// What the middle of the image shows of it, seen from an angle to its normal and one around it from +X, and
// what it is expected to, at the angles of each pixel.
void expect(const std::string& what, const UsdStageRefPtr& stage, double degrees, double around,
            const std::function<GfVec3d(double theta)>& expected, double slack = 0.02)
{
    const double theta = degrees * kPi / 180.0, phi = around * kPi / 180.0;
    Viewport view(stage, GfVec3d(std::sin(theta) * std::cos(phi), std::sin(theta) * std::sin(phi), std::cos(theta)) * 40.0,
                  16, {});
    const Image image = view.at(0).at("color");
    GfVec3d got(0.0);
    for (int y = kSize / 2 - 2; y < kSize / 2 + 2; ++y)
        for (int x = kSize / 2 - 2; x < kSize / 2 + 2; ++x)
            for (int c = 0; c < 3; ++c)
                got[c] += double(image[size_t(y * kSize + x) * 4 + size_t(c)]) / 16.0;
    const GfVec3d want = expected(theta);
    bool ok = true;
    for (int c = 0; c < 3; ++c)
        ok = ok && std::fabs(got[c] - want[c]) <= slack * std::max(want[c], 0.1);
    char text[160];
    std::snprintf(text, sizeof(text), ", %g degrees: (%.3f %.3f %.3f), expected (%.3f %.3f %.3f)", degrees, got[0], got[1],
                  got[2], want[0], want[1], want[2]);
    check(ok, what + text);
}

}  // namespace

int main()
{
    // Whole cones of 60 and 100 degrees: all of it up to 30, nothing from 50, a smooth step of the cosine between.
    const GfVec3f colour(1.0f, 0.5f, 0.25f);
    const auto cone = emitter("ND_conical_edf", {{"color", VtValue(colour)}, {"inner_angle", VtValue(60.0f)},
                                                 {"outer_angle", VtValue(100.0f)}});
    const auto conical = [&](double theta) {
        const double low = std::cos(50.0 * kPi / 180.0), high = std::cos(30.0 * kPi / 180.0);
        const double t = std::clamp((std::cos(theta) - low) / (high - low), 0.0, 1.0);
        return GfVec3d(colour) * (t * t * (3.0 - 2.0 * t));
    };
    for (const double degrees : {5.0, 25.0, 40.0, 45.0, 55.0})
        expect("conical_edf", cone, degrees, 20.0, conical);
    const auto sharp = emitter("ND_conical_edf", {{"color", VtValue(colour)}});
    for (const double degrees : {25.0, 35.0})
        expect("conical_edf without an outer cone", sharp, degrees, 20.0,
               [&](double theta) { return GfVec3d(colour) * (theta < kPi / 6.0 ? 1.0 : 0.0); });

    const auto fresnel = emitter("ND_generalized_schlick_edf", {{"color0", VtValue(GfVec3f(0.2f, 0.4f, 1.0f))},
                                                                {"color90", VtValue(GfVec3f(1.0f, 0.5f, 0.0f))},
                                                                {"exponent", VtValue(3.0f)}});
    for (const double degrees : {5.0, 45.0, 75.0})
        expect("generalized_schlick_edf", fresnel, degrees, 200.0, [](double theta) {
            const double x = std::pow(1.0 - std::cos(theta), 3.0);
            const GfVec3d c0(0.2, 0.4, 1.0), c90(1.0, 0.5, 0.0), base(2.0, 1.0, 0.5);
            return GfCompMult(base, c0 * (1.0 - x) + c90 * x);
        });

    // A profile of 3 + cos(phi) candela where it is over the axis' plane at 0 degrees around, which goes to none at
    // 90 degrees down in a line. As much light as a uniform one: over the hemisphere, the candela (1 - 2 theta /
    // pi)(3 + cos(phi)) come to 6 pi (1 - 2 / pi), and even ones of the colour to pi.
    {
        std::ofstream file("edf_test.ies");
        file << "IESNA:LM-63-2002\n[TEST] usdcc-render edf_test\nTILT=NONE\n1 1000 1 2 37 1 2 0 0 0\n1 1 1\n0 90\n";
        for (int h = 0; h <= 360; h += 10)
            file << h << ' ';
        file << '\n';
        for (int h = 0; h <= 360; h += 10)
            file << 3.0 + std::cos(h * kPi / 180.0) << " 0\n";
    }
    const auto measured = emitter("ND_measured_edf", {{"color", VtValue(colour)}, {"file", VtValue(SdfAssetPath("./edf_test.ies"))}});
    for (const double around : {0.0, 90.0, 180.0})
        for (const double degrees : {10.0, 45.0, 70.0})
            expect("measured_edf, " + std::to_string(int(around)) + " degrees around", measured, degrees, around, [&](double theta) {
                const double candela = (1.0 - 2.0 * theta / kPi) * (3.0 + std::cos(around * kPi / 180.0));
                const double all = 6.0 * kPi * (1.0 - 2.0 / kPi);
                return GfVec3d(colour) * (kPi * candela / (all * std::cos(theta)));
            }, 0.03);

    std::printf("edf_test: %d failure(s)\n", failures);
    return failures == 0 ? 0 : 1;
}

// Materials of more than one surface (UCR_MATERIAL_COMPOSITE), rendered: a mix of surface shaders looks like
// the mix of what they look like, with their opacity and their light, under a dome, under a light that is
// sampled and next to a wall that glows; lossless surfaces stay lossless together, glass with its inside too;
// and an edit of one renders what a new viewport of the edited stage does.
#include "viewport.h"


#include <pxr/usd/usdLux/domeLight.h>
#include <pxr/usd/usdLux/rectLight.h>
#include <pxr/usd/usdShade/material.h>
#include <pxr/usd/usdShade/materialBindingAPI.h>
#include <pxr/usd/usdShade/shader.h>

#include <array>
#include <tuple>

namespace {

using Inputs = std::vector<std::pair<const char*, VtValue>>;
using Colour = std::array<double, 3>;

const SdfPath kMaterial("/Mat");

UsdShadeShader addShader(const UsdStageRefPtr& stage, const char* name, const char* id, const Inputs& inputs)
{
    UsdShadeShader shader = UsdShadeShader::Define(stage, kMaterial.AppendChild(TfToken(name)));
    shader.CreateIdAttr().Set(TfToken(id));
    for (const auto& [input, value] : inputs)
    {
        const SdfValueTypeName type = value.IsHolding<float>()        ? SdfValueTypeNames->Float
                                      : value.IsHolding<std::string>() ? SdfValueTypeNames->String
                                      : value.IsHolding<bool>()        ? SdfValueTypeNames->Bool
                                                                       : SdfValueTypeNames->Color3f;
        shader.CreateInput(TfToken(input), type).Set(value);
    }
    return shader;
}

void setSurface(const UsdStageRefPtr& stage, const char* name)
{
    UsdShadeMaterial::Define(stage, kMaterial)
        .CreateSurfaceOutput()
        .ConnectToSource(UsdShadeShader(stage->GetPrimAtPath(kMaterial.AppendChild(TfToken(name)))).ConnectableAPI(),
                         TfToken("out"));
}

UsdGeomMesh addWall(const UsdStageRefPtr& stage, const char* path, const VtVec3fArray& points)
{
    UsdGeomMesh mesh = UsdGeomMesh::Define(stage, SdfPath(path));
    mesh.CreatePointsAttr().Set(points);
    mesh.CreateFaceVertexCountsAttr().Set(VtIntArray{4});
    mesh.CreateFaceVertexIndicesAttr().Set(VtIntArray{0, 1, 2, 3});
    mesh.CreateSubdivisionSchemeAttr().Set(UsdGeomTokens->none);
    mesh.CreateDoubleSidedAttr().Set(true);
    return mesh;
}

void addDome(const UsdStageRefPtr& stage, float intensity)
{
    UsdLuxDomeLight::Define(stage, SdfPath("/Dome")).CreateIntensityAttr().Set(intensity);
}

// The surfaces to mix, and their mixes, by a value or by a primvar that says the same.
constexpr float kAmount = 0.3f;

void addMaterials(const UsdStageRefPtr& stage, const Inputs& a, const Inputs& b)
{
    UsdShadeMaterial::Define(stage, kMaterial);
    const UsdShadeShader fg = addShader(stage, "a", "ND_open_pbr_surface_surfaceshader", a);
    const UsdShadeShader bg = addShader(stage, "b", "ND_open_pbr_surface_surfaceshader", b);
    const UsdShadeShader amount =
        addShader(stage, "amount", "ND_geompropvalue_float", {{"geomprop", VtValue(std::string("amount"))}});
    for (const char* name : {"mix", "varying"})
    {
        UsdShadeShader mix = addShader(stage, name, "ND_mix_surfaceshader", {{"mix", VtValue(kAmount)}});
        mix.CreateInput(TfToken("fg"), SdfValueTypeNames->Token).ConnectToSource(fg.ConnectableAPI(), TfToken("out"));
        mix.CreateInput(TfToken("bg"), SdfValueTypeNames->Token).ConnectToSource(bg.ConnectableAPI(), TfToken("out"));
        if (std::string(name) == "varying")
            mix.GetInput(TfToken("mix")).ConnectToSource(amount.ConnectableAPI(), TfToken("out"));
    }
}

void bind(const UsdGeomGprim& prim, const UsdStageRefPtr& stage)
{
    UsdGeomPrimvarsAPI(prim).CreatePrimvar(TfToken("amount"), SdfValueTypeNames->Float, UsdGeomTokens->constant).Set(kAmount);
    UsdShadeMaterialBindingAPI::Apply(prim.GetPrim()).Bind(UsdShadeMaterial(stage->GetPrimAtPath(kMaterial)));
}

std::map<std::string, Image> render(const UsdStageRefPtr& stage, int samples)
{
    Viewport view(stage, GfVec3d(0, 0, 4), samples, {});
    view.set("ucr:clampIndirect", VtValue(0.0f));
    view.set("ucr:glossyFilter", VtValue(0.0f));
    view.set("ucr:maxBounces", VtValue(16));
    return view.at(2);
}

// The mean of a block of pixels.
Colour mean(const Image& image, int x0, int y0, int size)
{
    Colour sum{};
    for (int y = y0; y < y0 + size; ++y)
        for (int x = x0; x < x0 + size; ++x)
            for (int c = 0; c < 3; ++c)
                sum[c] += double(image[size_t(y * kSize + x) * 4 + c]) / double(size * size);
    return sum;
}

// The most that blocks of one image are off from the mix of those of two, as a part of the mix.
void checkMix(const Image& got, const Image& a, const Image& b, double slack, const std::string& what)
{
    constexpr int kBlock = 16;
    double off = 0.0;
    for (int y = kSize / 2 - 2 * kBlock; y < kSize / 2 + 2 * kBlock; y += kBlock)
        for (int x = kSize / 2 - 2 * kBlock; x < kSize / 2 + 2 * kBlock; x += kBlock)
        {
            const Colour g = mean(got, x, y, kBlock), fg = mean(a, x, y, kBlock), bg = mean(b, x, y, kBlock);
            for (int c = 0; c < 3; ++c)
            {
                const double expected = double(kAmount) * fg[c] + (1.0 - double(kAmount)) * bg[c];
                const double apart = std::fabs(g[c] - expected) / std::max(expected, 0.02);
                off = std::max(off, std::isfinite(apart) ? apart : HUGE_VAL);
            }
        }
    char text[64];
    std::snprintf(text, sizeof(text), ": %.2f%% off at most", 100.0 * off);
    check(off <= slack, what + text);
}

const Inputs kRed = {{"base_color", VtValue(GfVec3f(0.8f, 0.2f, 0.1f))}, {"specular_weight", VtValue(0.0f)}};
const Inputs kCopper = {{"base_color", VtValue(GfVec3f(0.9f, 0.6f, 0.4f))}, {"base_metalness", VtValue(1.0f)},
                        {"specular_roughness", VtValue(0.4f)}};
const Inputs kGlass = {{"transmission_weight", VtValue(1.0f)}, {"specular_roughness", VtValue(0.2f)}};
const Inputs kWhite = {{"base_color", VtValue(GfVec3f(1.0f))}, {"base_diffuse_roughness", VtValue(0.0f)},
                       {"specular_weight", VtValue(0.0f)}};

Inputs with(Inputs inputs, const Inputs& more)
{
    inputs.insert(inputs.end(), more.begin(), more.end());
    return inputs;
}

void testMixes()
{
    const Inputs glow = {{"geometry_opacity", VtValue(0.8f)}, {"emission_luminance", VtValue(1.0f)},
                         {"emission_color", VtValue(GfVec3f(0.5f, 0.3f, 0.1f))}};
    const Inputs sheer = {{"geometry_opacity", VtValue(0.4f)}};
    for (const bool seeThrough : {false, true})
        for (const bool light : {false, true})
        {
            UsdStageRefPtr stage = UsdStage::CreateInMemory();
            addMaterials(stage, seeThrough ? with(kRed, glow) : kRed, seeThrough ? with(kCopper, sheer) : kCopper);
            bind(addWall(stage, "/Wall", {{-2, -2, 0}, {2, -2, 0}, {2, 2, 0}, {-2, 2, 0}}), stage);
            addDome(stage, light ? 0.1f : 1.0f);
            if (light)
            {
                UsdLuxRectLight rect = UsdLuxRectLight::Define(stage, SdfPath("/Rect"));
                rect.CreateIntensityAttr().Set(10.0f);
                rect.AddTranslateOp().Set(GfVec3d(1.0, 0.8, 5.0));
            }
            std::map<std::string, Image> images;
            for (const char* name : {"a", "b", "mix", "varying"})
            {
                setSurface(stage, name);
                images[name] = render(stage, 128).at("color");
            }
            const std::string where = std::string(seeThrough ? " with opacity and emission" : "") +
                                      (light ? " under a light" : " under a dome");
            checkMix(images["mix"], images["a"], images["b"], 0.025, "a mix" + where);
            checkMix(images["varying"], images["a"], images["b"], 0.025, "a mix by a primvar" + where);
        }
}

void testFurnace()
{
    for (const auto& [what, a, b] : std::vector<std::tuple<const char*, Inputs, Inputs>>{
             {"glass and white", kGlass, kWhite}, {"white and glass", kWhite, kGlass}, {"glass and glass", kGlass,
              {{"transmission_weight", VtValue(1.0f)}, {"specular_ior", VtValue(1.3f)}}}})
        for (const char* name : {"mix", "varying"})
        {
            UsdStageRefPtr stage = UsdStage::CreateInMemory();
            addMaterials(stage, a, b);
            setSurface(stage, name);
            bind(UsdGeomSphere::Define(stage, SdfPath("/Sphere")), stage);
            addDome(stage, 1.0f);
            const Colour got = mean(render(stage, 64).at("color"), kSize / 2 - 16, kSize / 2 - 16, 32);
            const double off = std::max({std::fabs(got[0] - 1.0), std::fabs(got[1] - 1.0), std::fabs(got[2] - 1.0)});
            check(off <= 0.03, std::string("a furnace of ") + what + ", " + name + ": " + std::to_string(got[1]));
        }
}

// A wall lit by one next to it that glows, which no other light does.
void testEmitters()
{
    const auto litBy = [](const Inputs& a, const Inputs& b, const char* surface) {
        UsdStageRefPtr stage = UsdStage::CreateInMemory();
        addMaterials(stage, a, b);
        setSurface(stage, surface);
        bind(addWall(stage, "/Glow", {{-3, -1, 0.5f}, {-3, -1, 2.5f}, {-3, 1, 2.5f}, {-3, 1, 0.5f}}), stage);
        addWall(stage, "/Wall", {{-2, -2, 0}, {2, -2, 0}, {2, 2, 0}, {-2, 2, 0}});
        addDome(stage, 1e-6f);  // or there is a default light
        return mean(render(stage, 256).at("color"), kSize / 2 - 32, kSize / 2 - 32, 64)[1];
    };
    const auto glow = [](float luminance, float opacity) {
        return Inputs{{"base_weight", VtValue(0.0f)}, {"specular_weight", VtValue(0.0f)},
                      {"emission_luminance", VtValue(luminance)}, {"geometry_opacity", VtValue(opacity)}};
    };
    const auto close = [](double got, double expected, const std::string& what) {
        check(expected > 1e-3 && std::fabs(got / expected - 1.0) <= 0.03,
              what + ": " + std::to_string(got) + " (expected " + std::to_string(expected) + ")");
    };
    const double one = litBy(glow(10.0f, 1.0f), {}, "a");
    close(litBy(glow(10.0f, 0.5f), {}, "a"), 0.5 * one, "the light of an emitter of half opacity");
    const Inputs black = glow(0.0f, 1.0f);
    close(litBy(glow(10.0f, 1.0f), black, "mix"), double(kAmount) * one, "the light of a mix with an emitter");
    close(litBy(glow(10.0f, 1.0f), black, "varying"), double(kAmount) * one, "the light of a mix with an emitter by a primvar");
    close(litBy(glow(10.0f, 0.5f), with(kRed, {{"geometry_opacity", VtValue(0.2f)}}), "mix"), 0.5 * double(kAmount) * one,
         "the light of a mix of sheer surfaces");
}

// A metal wall seen at 45 degrees with a light at the camera, which it mirrors away, or sends back.
void testRetroreflection()
{
    const auto seen = [](bool back) {
        UsdStageRefPtr stage = UsdStage::CreateInMemory();
        UsdShadeMaterial::Define(stage, kMaterial);
        const UsdShadeShader metal = addShader(stage, "metal", "ND_conductor_bsdf", {{"retroreflective", VtValue(back)}});
        UsdShadeShader(metal).CreateInput(TfToken("roughness"), SdfValueTypeNames->Float2).Set(GfVec2f(0.04f));
        UsdShadeShader surface = addShader(stage, "surface", "ND_surface", {});
        surface.CreateInput(TfToken("bsdf"), SdfValueTypeNames->Token).ConnectToSource(metal.ConnectableAPI(), TfToken("out"));
        setSurface(stage, "surface");
        bind(addWall(stage, "/Wall", {{-2, -2, 2}, {2, -2, -2}, {2, 2, -2}, {-2, 2, 2}}), stage);
        UsdLuxRectLight rect = UsdLuxRectLight::Define(stage, SdfPath("/Rect"));
        rect.CreateIntensityAttr().Set(10.0f);
        rect.AddTranslateOp().Set(GfVec3d(0.0, 0.0, 4.5));
        return mean(render(stage, 32).at("color"), kSize / 2 - 8, kSize / 2 - 8, 16)[0];
    };
    const double away = seen(false), back = seen(true);
    check(back > 1.0 && away < 0.05 * back,
          "a retroreflective wall: " + std::to_string(back) + ", and one that is not: " + std::to_string(away));
}

void testEdits()
{
    UsdStageRefPtr stage = UsdStage::CreateInMemory();
    addMaterials(stage, kRed, kCopper);
    setSurface(stage, "mix");
    bind(addWall(stage, "/Wall", {{-2, -2, 0}, {2, -2, 0}, {2, 2, 0}, {-2, 2, 0}}), stage);
    addDome(stage, 1.0f);
    Viewport view(stage, GfVec3d(0, 0, 4), 16, {});
    view.at(0);
    const auto input = [&](const char* shader, const char* name) {
        return UsdShadeShader(stage->GetPrimAtPath(kMaterial.AppendChild(TfToken(shader)))).GetInput(TfToken(name));
    };
    const auto compare = [&](const std::string& what) {
        const Image edited = view.at(0).at("color");
        checkSame(edited, Viewport(stage, GfVec3d(0, 0, 4), 16, {}).at(0).at("color"), what);
    };
    input("mix", "mix").Set(0.8f);
    compare("an edit of the amount of a mix");
    input("a", "base_color").Set(GfVec3f(0.1f, 0.2f, 0.9f));
    compare("an edit of a surface of a mix");
    input("mix", "mix").Set(1.0f);
    compare("an edit that leaves one surface");
    input("mix", "mix").Set(0.5f);
    compare("an edit that brings the other back");
    setSurface(stage, "a");
    compare("a mix taken off");
}

}  // namespace

int main()
{
    testMixes();
    testFurnace();
    testEmitters();
    testRetroreflection();
    testEdits();
    std::printf("composite_test: %d failure(s)\n", failures);
    return failures == 0 ? 0 : 1;
}

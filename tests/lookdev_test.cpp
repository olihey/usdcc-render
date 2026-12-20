// Phase 4 path-traced lookdev verification (docs/MATERIAL_VERIFICATION_PLAN.md):
//   1. Cross-surface translation equivalence (end-to-end rendered):
//      - gltf_pbr == open_pbr_surface
//      - standard_surface == open_pbr_surface (via ND_standard_surface_to_open_pbr_surface)
//      - UsdPreviewSurface == open_pbr_surface
//      - surface_unlit exact emission
//   2. Volumetric glass Beer-Lambert transmittance: slab thickness d = 2, ior = 1 ->
//      exact transmittance T = transmission_color^(d / transmission_depth).
//   3. Thin-film iridescence: chromatic interference separation & energy conservation.
//   4. Clearcoat darkening (coat_darkening = 1 vs 0) and independent geometry_coat_normal.
//   5. Anisotropic brushed metal: rotating geometry_tangent by 90 deg rotates the highlight.
//
// Runs on both Metal (lookdev_test) and CPU (cpu_lookdev_test) via CTest.
#include "viewport.h"

#include <pxr/usd/usdLux/distantLight.h>
#include <pxr/usd/usdLux/domeLight.h>
#include <pxr/usd/usdShade/material.h>
#include <pxr/usd/usdShade/materialBindingAPI.h>
#include <pxr/usd/usdShade/shader.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

PXR_NAMESPACE_USING_DIRECTIVE

namespace {

Image renderLit(UsdStageRefPtr stage, const GfVec3d& eye, int samples = 32)
{
    Viewport vp(stage, eye, samples, {});
    vp.set("ucr:clampIndirect", VtValue(0.0f));
    vp.set("ucr:glossyFilter", VtValue(0.0f));
    vp.set("ucr:maxBounces", VtValue(12));
    return vp.at(2).at("color");
}

GfVec3f diskMean(const Image& img, int half = 12)
{
    GfVec3d sum(0.0);
    int n = 0;
    const int cx = kSize / 2, cy = kSize / 2;
    for (int y = cy - half; y <= cy + half; ++y)
        for (int x = cx - half; x <= cx + half; ++x)
        {
            const size_t p = size_t(y * kSize + x) * 4;
            sum += GfVec3d(img[p], img[p + 1], img[p + 2]);
            ++n;
        }
    return GfVec3f(sum / double(n));
}

double diskRmse(const Image& a, const Image& b, int half = 16)
{
    double sum2 = 0.0;
    int n = 0;
    const int cx = kSize / 2, cy = kSize / 2;
    for (int y = cy - half; y <= cy + half; ++y)
        for (int x = cx - half; x <= cx + half; ++x)
        {
            const size_t p = size_t(y * kSize + x) * 4;
            for (int c = 0; c < 3; ++c)
            {
                const double d = double(a[p + c]) - double(b[p + c]);
                sum2 += d * d;
                ++n;
            }
        }
    return std::sqrt(sum2 / double(n));
}

std::string fmt3(const GfVec3f& v)
{
    char buf[96];
    std::snprintf(buf, sizeof(buf), "(%.4f, %.4f, %.4f)", v[0], v[1], v[2]);
    return buf;
}

UsdStageRefPtr makeLitSphereStage(const std::string& shaderId,
                                  const std::vector<std::pair<std::string, VtValue>>& params,
                                  bool addDistantLight = true,
                                  float domeIntensity = 0.35f)
{
    UsdStageRefPtr stage = UsdStage::CreateInMemory();

    UsdLuxDomeLight dome = UsdLuxDomeLight::Define(stage, SdfPath("/Dome"));
    dome.CreateIntensityAttr().Set(domeIntensity);
    dome.CreateColorAttr().Set(GfVec3f(1.0f, 1.0f, 1.0f));

    if (addDistantLight)
    {
        UsdLuxDistantLight sun = UsdLuxDistantLight::Define(stage, SdfPath("/Sun"));
        sun.CreateIntensityAttr().Set(3.0f);
        sun.CreateAngleAttr().Set(4.0f);
        sun.CreateColorAttr().Set(GfVec3f(1.0f, 0.95f, 0.85f));
        sun.AddRotateXOp().Set(-35.0f);
        sun.AddRotateYOp().Set(30.0f);
    }

    UsdGeomSphere sphere = UsdGeomSphere::Define(stage, SdfPath("/Sphere"));
    sphere.CreateRadiusAttr().Set(1.0);

    UsdShadeMaterial mat = UsdShadeMaterial::Define(stage, SdfPath("/Mat"));
    UsdShadeShader sh = UsdShadeShader::Define(stage, SdfPath("/Mat/Shader"));
    sh.CreateIdAttr().Set(TfToken(shaderId));
    for (const auto& [name, val] : params)
    {
        if (val.IsHolding<float>())
            sh.CreateInput(TfToken(name), SdfValueTypeNames->Float).Set(val.UncheckedGet<float>());
        else if (val.IsHolding<int>())
            sh.CreateInput(TfToken(name), SdfValueTypeNames->Int).Set(val.UncheckedGet<int>());
        else if (val.IsHolding<bool>())
            sh.CreateInput(TfToken(name), SdfValueTypeNames->Bool).Set(val.UncheckedGet<bool>());
        else if (val.IsHolding<GfVec3f>())
            sh.CreateInput(TfToken(name), SdfValueTypeNames->Color3f).Set(val.UncheckedGet<GfVec3f>());
    }
    const char* outName = shaderId == "UsdPreviewSurface" ? "surface" : "out";
    mat.CreateSurfaceOutput().ConnectToSource(sh.CreateOutput(TfToken(outName), SdfValueTypeNames->Token));
    UsdShadeMaterialBindingAPI::Apply(sphere.GetPrim()).Bind(mat);
    return stage;
}

// ================================================================================================
// 1. Cross-surface translation equivalence (gltf_pbr, standard_surface, UsdPreviewSurface, unlit)
// ================================================================================================
void testTranslationEquivalence()
{
    const GfVec3d eye(0, 0, 3.8);

    // 1a. gltf_pbr vs open_pbr_surface (coated gold metal).
    {
        const GfVec3f gold(0.95f, 0.72f, 0.28f);
        const Image ref = renderLit(makeLitSphereStage("ND_open_pbr_surface_surfaceshader", {
            {"base_weight", VtValue(1.0f)}, {"base_color", VtValue(gold)},
            {"base_metalness", VtValue(1.0f)}, {"specular_roughness", VtValue(0.25f)},
            {"coat_weight", VtValue(0.6f)}, {"coat_roughness", VtValue(0.15f)},
            {"coat_ior", VtValue(1.5f)}, {"coat_darkening", VtValue(0.0f)},
        }), eye, 16);
        const Image gltf = renderLit(makeLitSphereStage("ND_gltf_pbr_surfaceshader", {
            {"base_color", VtValue(gold)}, {"metallic", VtValue(1.0f)},
            {"roughness", VtValue(0.25f)}, {"clearcoat", VtValue(0.6f)},
            {"clearcoat_roughness", VtValue(0.15f)},
        }), eye, 16);
        const double rmse = diskRmse(ref, gltf);
        check(rmse < 1e-4, "lookdev gltf_pbr == open_pbr_surface (rmse=" + std::to_string(rmse) + ")");
    }

    // 1b. standard_surface vs open_pbr_surface (blue glossy dielectric with coat).
    {
        const GfVec3f blue(0.15f, 0.35f, 0.85f);
        const Image ref = renderLit(makeLitSphereStage("ND_open_pbr_surface_surfaceshader", {
            {"base_weight", VtValue(1.0f)}, {"base_color", VtValue(blue)},
            {"specular_weight", VtValue(1.0f)}, {"specular_roughness", VtValue(0.3f)},
            {"specular_ior", VtValue(1.5f)},
            {"coat_weight", VtValue(0.5f)}, {"coat_roughness", VtValue(0.1f)},
            {"coat_ior", VtValue(1.5f)}, {"coat_darkening", VtValue(0.0f)},
        }), eye, 16);
        const Image ss = renderLit(makeLitSphereStage("ND_standard_surface_surfaceshader", {
            {"base", VtValue(1.0f)}, {"base_color", VtValue(blue)},
            {"specular", VtValue(1.0f)}, {"specular_roughness", VtValue(0.3f)},
            {"specular_IOR", VtValue(1.5f)},
            {"coat", VtValue(0.5f)}, {"coat_roughness", VtValue(0.1f)},
            {"coat_IOR", VtValue(1.5f)},
        }), eye, 16);
        const double rmse = diskRmse(ref, ss);
        check(rmse < 1e-3, "lookdev standard_surface == open_pbr_surface (rmse=" + std::to_string(rmse) + ")");
    }

    // 1c. UsdPreviewSurface vs open_pbr_surface (matte red plastic with clearcoat).
    {
        const GfVec3f red(0.75f, 0.15f, 0.12f);
        const Image ref = renderLit(makeLitSphereStage("ND_open_pbr_surface_surfaceshader", {
            {"base_weight", VtValue(1.0f)}, {"base_color", VtValue(red)},
            {"base_metalness", VtValue(0.0f)}, {"specular_roughness", VtValue(0.4f)},
            {"specular_ior", VtValue(1.5f)},
            {"coat_weight", VtValue(0.4f)}, {"coat_roughness", VtValue(0.1f)},
            {"coat_ior", VtValue(1.5f)}, {"coat_darkening", VtValue(0.0f)},
        }), eye, 16);
        const Image ups = renderLit(makeLitSphereStage("UsdPreviewSurface", {
            {"diffuseColor", VtValue(red)}, {"metallic", VtValue(0.0f)},
            {"roughness", VtValue(0.4f)}, {"ior", VtValue(1.5f)},
            {"clearcoat", VtValue(0.4f)}, {"clearcoatRoughness", VtValue(0.1f)},
        }), eye, 16);
        const double rmse = diskRmse(ref, ups);
        check(rmse < 1e-4, "lookdev UsdPreviewSurface == open_pbr_surface (rmse=" + std::to_string(rmse) + ")");
    }

    // 1d. surface_unlit exact emission independent of lights.
    {
        const Image img = renderLit(makeLitSphereStage("ND_surface_unlit", {
            {"emission", VtValue(2.0f)},
            {"emission_color", VtValue(GfVec3f(0.3f, 0.5f, 0.7f))},
        }, true, 1.0f), eye, 4);
        const GfVec3f mean = diskMean(img);
        const GfVec3f exp(0.6f, 1.0f, 1.4f);
        const bool ok = std::fabs(mean[0] - exp[0]) < 1e-3f &&
                        std::fabs(mean[1] - exp[1]) < 1e-3f &&
                        std::fabs(mean[2] - exp[2]) < 1e-3f;
        check(ok, "lookdev surface_unlit got " + fmt3(mean) + " exp " + fmt3(exp));
    }
}

// ================================================================================================
// 2. Volumetric glass Beer-Lambert transmittance: T = color^(d / depth)
// ================================================================================================
void testBeerLambertVolume()
{
    // Closed box spanning [-2, 2] x [-2, 2] x [-1, 1] (thickness d = 2.0 along Z) in front of
    // a uniform white dome (L = 1). With specular_ior = 1.0 and specular_roughness = 0.0,
    // Fresnel reflection is 0 and rays pass straight through distance d = 2.0 inside the medium.
    auto evalSlab = [](const GfVec3f& color, float depth) {
        UsdStageRefPtr stage = UsdStage::CreateInMemory();
        UsdLuxDomeLight dome = UsdLuxDomeLight::Define(stage, SdfPath("/Dome"));
        dome.CreateIntensityAttr().Set(1.0f);
        dome.CreateColorAttr().Set(GfVec3f(1.0f));

        UsdGeomMesh box = UsdGeomMesh::Define(stage, SdfPath("/Slab"));
        VtVec3fArray pts = {
            {-2, -2, -1}, {2, -2, -1}, {2, 2, -1}, {-2, 2, -1},
            {-2, -2,  1}, {2, -2,  1}, {2, 2,  1}, {-2, 2,  1},
        };
        box.CreatePointsAttr().Set(pts);
        box.CreateFaceVertexCountsAttr().Set(VtIntArray(6, 4));
        // Outward-facing winding (CCW from outside).
        box.CreateFaceVertexIndicesAttr().Set(VtIntArray({
            4, 5, 6, 7,  // +Z front
            1, 0, 3, 2,  // -Z back
            5, 1, 2, 6,  // +X
            0, 4, 7, 3,  // -X
            7, 6, 2, 3,  // +Y
            0, 1, 5, 4,  // -Y
        }));
        box.CreateSubdivisionSchemeAttr().Set(UsdGeomTokens->none);

        UsdShadeMaterial mat = UsdShadeMaterial::Define(stage, SdfPath("/Mat"));
        UsdShadeShader sh = UsdShadeShader::Define(stage, SdfPath("/Mat/Shader"));
        sh.CreateIdAttr().Set(TfToken("ND_open_pbr_surface_surfaceshader"));
        sh.CreateInput(TfToken("base_weight"), SdfValueTypeNames->Float).Set(0.0f);
        sh.CreateInput(TfToken("specular_weight"), SdfValueTypeNames->Float).Set(1.0f);
        sh.CreateInput(TfToken("specular_roughness"), SdfValueTypeNames->Float).Set(0.0f);
        sh.CreateInput(TfToken("specular_ior"), SdfValueTypeNames->Float).Set(1.0f);
        sh.CreateInput(TfToken("transmission_weight"), SdfValueTypeNames->Float).Set(1.0f);
        sh.CreateInput(TfToken("transmission_color"), SdfValueTypeNames->Color3f).Set(color);
        sh.CreateInput(TfToken("transmission_depth"), SdfValueTypeNames->Float).Set(depth);
        sh.CreateInput(TfToken("geometry_thin_walled"), SdfValueTypeNames->Bool).Set(false);
        mat.CreateSurfaceOutput().ConnectToSource(sh.CreateOutput(TfToken("out"), SdfValueTypeNames->Token));
        UsdShadeMaterialBindingAPI::Apply(box.GetPrim()).Bind(mat);

        const Image img = renderLit(stage, GfVec3d(0, 0, 12), 64);
        return diskMean(img, 4);
    };

    const GfVec3f col(0.8f, 0.5f, 0.25f);
    // depth = 2.0 == slab thickness -> T = col^1
    const GfVec3f t1 = evalSlab(col, 2.0f);
    check(std::fabs(t1[0] - 0.8f) < 0.01f && std::fabs(t1[1] - 0.5f) < 0.01f && std::fabs(t1[2] - 0.25f) < 0.01f,
          "lookdev Beer-Lambert d==depth got " + fmt3(t1) + " exp (0.8000, 0.5000, 0.2500)");

    // depth = 1.0 == half slab thickness -> T = col^2 = (0.64, 0.25, 0.0625)
    const GfVec3f t2 = evalSlab(col, 1.0f);
    check(std::fabs(t2[0] - 0.64f) < 0.01f && std::fabs(t2[1] - 0.25f) < 0.01f && std::fabs(t2[2] - 0.0625f) < 0.01f,
          "lookdev Beer-Lambert d==2*depth got " + fmt3(t2) + " exp (0.6400, 0.2500, 0.0625)");
}

// ================================================================================================
// 3. Thin-film iridescence & 4. Clearcoat darkening
// ================================================================================================
void testThinFilmAndCoatDarkening()
{
    const GfVec3d eye(0, 0, 3.8);

    // Thin-film on a dark conductor/dielectric produces strong chromatic interference while staying <= 1.
    {
        const Image img = renderLit(makeLitSphereStage("ND_open_pbr_surface_surfaceshader", {
            {"base_color", VtValue(GfVec3f(0.05f, 0.05f, 0.05f))},
            {"base_metalness", VtValue(0.0f)},
            {"specular_roughness", VtValue(0.05f)},
            {"specular_ior", VtValue(2.0f)},
            {"thin_film_weight", VtValue(1.0f)},
            {"thin_film_thickness", VtValue(0.45f)},
            {"thin_film_ior", VtValue(1.38f)},
        }, false, 1.0f), eye, 16);
        const GfVec3f c = diskMean(img, 8);
        const float spread = std::max({c[0], c[1], c[2]}) - std::min({c[0], c[1], c[2]});
        const float maxC = std::max({c[0], c[1], c[2]});
        check(spread > 0.05f && maxC <= 1.01f,
              "lookdev thin-film iridescence chromatic spread=" + std::to_string(spread) + " mean=" + fmt3(c));
    }

    // Clearcoat darkening: coat_darkening=1 darkens a colored rough substrate under coat compared to 0.
    {
        const GfVec3f red(0.8f, 0.15f, 0.15f);
        const Image noDark = renderLit(makeLitSphereStage("ND_open_pbr_surface_surfaceshader", {
            {"base_color", VtValue(red)}, {"specular_roughness", VtValue(0.5f)},
            {"coat_weight", VtValue(1.0f)}, {"coat_ior", VtValue(1.6f)},
            {"coat_roughness", VtValue(0.1f)}, {"coat_darkening", VtValue(0.0f)},
        }, false, 1.0f), eye, 32);
        const Image dark = renderLit(makeLitSphereStage("ND_open_pbr_surface_surfaceshader", {
            {"base_color", VtValue(red)}, {"specular_roughness", VtValue(0.5f)},
            {"coat_weight", VtValue(1.0f)}, {"coat_ior", VtValue(1.6f)},
            {"coat_roughness", VtValue(0.1f)}, {"coat_darkening", VtValue(1.0f)},
        }, false, 1.0f), eye, 32);
        const GfVec3f m0 = diskMean(noDark, 10), m1 = diskMean(dark, 10);
        // Darkening lowers luminance (especially in weaker G/B channels, raising saturation).
        const float lum0 = m0[0] + m0[1] + m0[2], lum1 = m1[0] + m1[1] + m1[2];
        check(lum1 < lum0 - 0.03f,
              "lookdev coat_darkening darkens substrate: off=" + fmt3(m0) + " on=" + fmt3(m1));
    }
}

// ================================================================================================
// 5. Anisotropic brushed metal & independent geometry_coat_normal
// ================================================================================================
void testAnisotropyAndCoatNormal()
{
    // Flat metallic quad in XY plane facing +Z, lit by a grazing distant light tilted along +X.
    // With high anisotropy (0.9), horizontal tangent (1,0,0) vs vertical tangent (0,1,0) stretches
    // the microfacet highlight orthogonally, giving a strong brightness difference at center.
    auto evalAniso = [](const GfVec3f& tangentDir) {
        UsdStageRefPtr stage = UsdStage::CreateInMemory();
        UsdLuxDistantLight light = UsdLuxDistantLight::Define(stage, SdfPath("/Light"));
        light.CreateIntensityAttr().Set(10.0f);
        light.CreateAngleAttr().Set(5.0f);
        light.AddRotateYOp().Set(40.0f);  // light comes from +X, +Z

        UsdGeomMesh quad = UsdGeomMesh::Define(stage, SdfPath("/Quad"));
        quad.CreatePointsAttr().Set(VtVec3fArray({{-2, -2, 0}, {2, -2, 0}, {2, 2, 0}, {-2, 2, 0}}));
        quad.CreateFaceVertexCountsAttr().Set(VtIntArray({4}));
        quad.CreateFaceVertexIndicesAttr().Set(VtIntArray({0, 1, 2, 3}));
        quad.CreateSubdivisionSchemeAttr().Set(UsdGeomTokens->none);

        UsdShadeMaterial mat = UsdShadeMaterial::Define(stage, SdfPath("/Mat"));
        UsdShadeShader sh = UsdShadeShader::Define(stage, SdfPath("/Mat/Shader"));
        sh.CreateIdAttr().Set(TfToken("ND_open_pbr_surface_surfaceshader"));
        sh.CreateInput(TfToken("base_color"), SdfValueTypeNames->Color3f).Set(GfVec3f(1.0f));
        sh.CreateInput(TfToken("base_metalness"), SdfValueTypeNames->Float).Set(1.0f);
        sh.CreateInput(TfToken("specular_roughness"), SdfValueTypeNames->Float).Set(0.35f);
        sh.CreateInput(TfToken("specular_roughness_anisotropy"), SdfValueTypeNames->Float).Set(0.9f);

        UsdShadeShader tConst = UsdShadeShader::Define(stage, SdfPath("/Mat/Tan"));
        tConst.CreateIdAttr().Set(TfToken("ND_constant_vector3"));
        tConst.CreateInput(TfToken("value"), SdfValueTypeNames->Vector3f).Set(tangentDir);
        sh.CreateInput(TfToken("geometry_tangent"), SdfValueTypeNames->Vector3f)
            .ConnectToSource(tConst.CreateOutput(TfToken("out"), SdfValueTypeNames->Vector3f));

        mat.CreateSurfaceOutput().ConnectToSource(sh.CreateOutput(TfToken("out"), SdfValueTypeNames->Token));
        UsdShadeMaterialBindingAPI::Apply(quad.GetPrim()).Bind(mat);

        const Image img = renderLit(stage, GfVec3d(0, 0, 4), 16);
        return diskMean(img, 8)[0];
    };

    const float anisoX = evalAniso(GfVec3f(1, 0, 0));
    const float anisoY = evalAniso(GfVec3f(0, 1, 0));
    const float ratio = std::max(anisoX, anisoY) / std::max(1e-4f, std::min(anisoX, anisoY));
    check(ratio > 2.0f,
          "lookdev anisotropic tangent rotation: T=(1,0,0)->" + std::to_string(anisoX) +
          " T=(0,1,0)->" + std::to_string(anisoY) + " (ratio=" + std::to_string(ratio) + ")");

    // Independent geometry_coat_normal: black base, mirror coat (roughness 0.05), light rotated
    // 40 deg around Y (coming from ~sin(40), 0, cos(40)); half-vector with camera (0,0,1) is
    // ~(sin(20), 0, cos(20)) = (0.342, 0, 0.940). Tilting coat normal to half-vector catches the
    // specular highlight, while default normal (0,0,1) misses it.
    auto evalCoatNormal = [](bool tiltCoat) {
        UsdStageRefPtr stage = UsdStage::CreateInMemory();
        UsdLuxDistantLight light = UsdLuxDistantLight::Define(stage, SdfPath("/Light"));
        light.CreateIntensityAttr().Set(20.0f);
        light.CreateAngleAttr().Set(4.0f);
        light.AddRotateYOp().Set(40.0f);

        UsdGeomMesh quad = UsdGeomMesh::Define(stage, SdfPath("/Quad"));
        quad.CreatePointsAttr().Set(VtVec3fArray({{-2, -2, 0}, {2, -2, 0}, {2, 2, 0}, {-2, 2, 0}}));
        quad.CreateFaceVertexCountsAttr().Set(VtIntArray({4}));
        quad.CreateFaceVertexIndicesAttr().Set(VtIntArray({0, 1, 2, 3}));
        quad.CreateSubdivisionSchemeAttr().Set(UsdGeomTokens->none);

        UsdShadeMaterial mat = UsdShadeMaterial::Define(stage, SdfPath("/Mat"));
        UsdShadeShader sh = UsdShadeShader::Define(stage, SdfPath("/Mat/Shader"));
        sh.CreateIdAttr().Set(TfToken("ND_open_pbr_surface_surfaceshader"));
        sh.CreateInput(TfToken("base_weight"), SdfValueTypeNames->Float).Set(0.0f);
        sh.CreateInput(TfToken("specular_weight"), SdfValueTypeNames->Float).Set(0.0f);
        sh.CreateInput(TfToken("coat_weight"), SdfValueTypeNames->Float).Set(1.0f);
        sh.CreateInput(TfToken("coat_roughness"), SdfValueTypeNames->Float).Set(0.06f);
        sh.CreateInput(TfToken("coat_ior"), SdfValueTypeNames->Float).Set(1.6f);

        if (tiltCoat)
        {
            UsdShadeShader cn = UsdShadeShader::Define(stage, SdfPath("/Mat/CoatN"));
            cn.CreateIdAttr().Set(TfToken("ND_constant_vector3"));
            cn.CreateInput(TfToken("value"), SdfValueTypeNames->Vector3f).Set(GfVec3f(0.34202f, 0.0f, 0.93969f));
            sh.CreateInput(TfToken("geometry_coat_normal"), SdfValueTypeNames->Vector3f)
                .ConnectToSource(cn.CreateOutput(TfToken("out"), SdfValueTypeNames->Vector3f));
        }

        mat.CreateSurfaceOutput().ConnectToSource(sh.CreateOutput(TfToken("out"), SdfValueTypeNames->Token));
        UsdShadeMaterialBindingAPI::Apply(quad.GetPrim()).Bind(mat);

        const Image img = renderLit(stage, GfVec3d(0, 0, 4), 16);
        return diskMean(img, 8)[0];
    };

    const float coatFlat = evalCoatNormal(false);
    const float coatTilt = evalCoatNormal(true);
    check(coatTilt > 10.0f * std::max(coatFlat, 1e-3f) && coatTilt > 0.5f,
          "lookdev geometry_coat_normal independent tilt: flat=" + std::to_string(coatFlat) +
          " tilted=" + std::to_string(coatTilt));
}

}  // namespace

int main()
{
    testTranslationEquivalence();
    testBeerLambertVolume();
    testThinFilmAndCoatDarkening();
    testAnisotropyAndCoatNormal();
    return failures == 0 ? 0 : 1;
}

// OpenPBR BSDF physical invariants & rendered white-furnace + specialization invariance tests:
//   1. Direct C++ verification of our OpenPBR wrapper (kernel/closure/openpbr.h):
//      - openpbr_sample weight == openpbr_eval(wi) / openpbr_pdf(wi) for every non-delta sample
//      - PDF integrates to 1 over the sphere (for non-delta BSDFs)
//      - Directional-hemispherical reflectance matches uniform MC integral of openpbr_eval
//      - Energy conservation (furnace <= 1.0, and == 1.0 for lossless white materials)
//   2. End-to-end rendered white furnace test via UsdImagingGL / hdUcr across open_pbr_surface,
//      standard_surface (translated), and UsdPreviewSurface under a uniform white dome.
//   3. Feature-constant specialization invariance: rendering a simple material with specialized
//      UCR_FEATURE_* constants vs. all OpenPBR features active must produce identical pixels.
#include "kernel/closure/bsdf.h"
#include "kernel/closure/chiang_hair.h"
#include "kernel/closure/openpbr.h"
#include "kernel/closure/wavelength.h"
#include "viewport.h"

#include <pxr/usd/usdGeom/basisCurves.h>
#include <pxr/usd/usdLux/domeLight.h>
#include <pxr/usd/usdShade/material.h>
#include <pxr/usd/usdShade/materialBindingAPI.h>
#include <pxr/usd/usdShade/shader.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

PXR_NAMESPACE_USING_DIRECTIVE

namespace {

// Deterministic PCG32 for Monte Carlo BSDF checks.
struct Rng
{
    uint64_t state = 0x853c49e6748fea9bull;
    uint32_t nextU32()
    {
        uint64_t old = state;
        state = old * 6364136223846793005ull + 1442695040888963407ull;
        uint32_t xorshifted = uint32_t(((old >> 18u) ^ old) >> 27u);
        uint32_t rot = uint32_t(old >> 59u);
        return (xorshifted >> rot) | (xorshifted << ((-rot) & 31u));
    }
    float next() { return float(nextU32() >> 8) * (1.0f / 16777216.0f); }
    // Draws in a fixed order: the order in which arguments are evaluated is the compiler's choice,
    // and the tests should see the same numbers everywhere.
    vec3 next3()
    {
        const float a = next(), b = next(), c = next();
        return vec3(a, b, c);
    }
};

vec3 uniformSphere(float u0, float u1)
{
    const float z = 1.0f - 2.0f * u0;
    const float r = std::sqrt(std::max(0.0f, 1.0f - z * z));
    const float phi = 2.0f * 3.14159265358979323846f * u1;
    return vec3(r * std::cos(phi), r * std::sin(phi), z);
}

// Sample direction around unit axis `dir` with pdf = (n + 1) / (2 pi) * max(0, dot(w, dir))^n.
vec3 samplePowerCos(const vec3& dir, float n, float u0, float u1)
{
    const float cosA = std::pow(std::max(1e-7f, u0), 1.0f / (n + 1.0f));
    const float sinA = std::sqrt(std::max(0.0f, 1.0f - cosA * cosA));
    const float phi = 2.0f * 3.14159265358979323846f * u1;
    const vec3 up = std::fabs(dir.z) < 0.999f ? vec3(0, 0, 1) : vec3(1, 0, 0);
    const vec3 tx = normalize(cross(up, dir));
    const vec3 ty = cross(dir, tx);
    return normalize(tx * (sinA * std::cos(phi)) + ty * (sinA * std::sin(phi)) + dir * cosA);
}

float pdfPowerCos(const vec3& w, const vec3& dir, float n)
{
    const float c = dot(w, dir);
    if (c <= 0.0f)
        return 0.0f;
    return (n + 1.0f) * (1.0f / (2.0f * 3.14159265358979323846f)) * std::pow(c, n);
}

struct BsdfCase
{
    const char* name;
    OpenPBR_ResolvedInputs inputs;
    bool expectUnitFurnace;
    bool hasDelta;
};

OpenPBR_ResolvedInputs baseWhite()
{
    OpenPBR_ResolvedInputs in = openpbr_make_default_resolved_inputs();
    in.base_weight = 1.0f;
    in.base_color = vec3(1.0f);
    in.base_diffuse_roughness = 0.0f;
    in.base_metalness = 0.0f;
    in.specular_weight = 1.0f;
    in.specular_color = vec3(1.0f);
    in.specular_roughness = 0.3f;
    in.specular_ior = 1.5f;
    in.coat_weight = 0.0f;
    in.coat_color = vec3(1.0f);
    in.coat_roughness = 0.2f;
    in.coat_ior = 1.6f;
    in.coat_darkening = 0.0f;
    in.fuzz_weight = 0.0f;
    in.fuzz_color = vec3(1.0f);
    in.fuzz_roughness = 0.5f;
    in.transmission_weight = 0.0f;
    in.transmission_color = vec3(1.0f);
    in.geometry_opacity = 1.0f;
    in.geometry_thin_walled = false;
    in.geometry_basis = openpbr_make_basis(vec3(0, 0, 1), vec3(1, 0, 0), 1.0f);
    in.geometry_coat_basis = in.geometry_basis;
    return in;
}

std::vector<BsdfCase> directCases()
{
    std::vector<BsdfCase> cases;

    {
        auto in = baseWhite();
        in.specular_weight = 0.0f;
        cases.push_back({"lambert", in, true, false});
    }
    {
        auto in = baseWhite();
        in.specular_weight = 0.0f;
        in.base_diffuse_roughness = 0.85f;
        cases.push_back({"oren_nayar_rough_diffuse", in, true, false});
    }
    for (float r : {0.1f, 0.4f, 0.9f})
    {
        auto in = baseWhite();
        in.specular_roughness = r;
        cases.push_back({r < 0.2f ? "dielectric_r01" : (r < 0.6f ? "dielectric_r04" : "dielectric_r09"),
                         in, true, false});
    }
    for (float r : {0.1f, 0.4f, 0.9f})
    {
        auto in = baseWhite();
        in.base_metalness = 1.0f;
        in.specular_roughness = r;
        cases.push_back({r < 0.2f ? "metal_r01" : (r < 0.6f ? "metal_r04" : "metal_r09"),
                         in, true, false});
    }
    {
        auto in = baseWhite();
        in.coat_weight = 1.0f;
        in.coat_roughness = 0.25f;
        in.coat_darkening = 0.0f;
        // OpenPBR 1.1 coat-over-substrate does not add full interreflection compensation (~0.92).
        cases.push_back({"clearcoat_white", in, false, false});
    }
    {
        auto in = baseWhite();
        in.fuzz_weight = 1.0f;
        in.fuzz_roughness = 0.5f;
        // OpenPBR 1.1 LTC fuzz is conservatively energy-conserving (~0.90).
        cases.push_back({"fuzz_white", in, false, false});
    }
    {
        auto in = baseWhite();
        in.transmission_weight = 1.0f;
        in.specular_roughness = 0.25f;
        in.geometry_thin_walled = true;
        cases.push_back({"thin_walled_glass", in, true, false});
    }
    {
        auto in = baseWhite();
        in.transmission_weight = 1.0f;
        in.specular_roughness = 0.25f;
        in.geometry_thin_walled = false;
        cases.push_back({"solid_glass_r025", in, true, false});
    }

    return cases;
}

// A BSDF by itself: that its samples, values and pdfs agree and that it keeps energy. For the
// reference BSDF and for the fast one, through what the path tracer calls (kernel/closure/bsdf.h).
void runDirectBsdfTests(bool fast)
{
    const std::vector<BsdfCase> cases = directCases();
    const std::string which = fast ? "fast bsdf " : "bsdf ";

    const float cosThetas[] = {0.95f, 0.5f, 0.2f};
    const int kSamples = 16384;
    const int kUniformSamples = 65536;

    for (const BsdfCase& bc : cases)
    {
        double worstWeightErr = 0.0;
        double worstPdfIntErr = 0.0;
        double worstEvalVsSampleErr = 0.0;
        double worstFurnaceErr = 0.0;
        double maxReflectance = 0.0;

        for (float cosT : cosThetas)
        {
            const float sinT = std::sqrt(std::max(0.0f, 1.0f - cosT * cosT));
            const vec3 wo = vec3(sinT, 0.0f, cosT);
            const UcrBsdf prepared =
                ucr_bsdf_prepare(fast, bc.inputs, vec3(1.0f), OpenPBR_BaseRgbWavelengths_nm, OpenPBR_VacuumIor, wo);

            // 1. Sample consistency & directional hemispherical reflectance via importance sampling.
            Rng rng;
            double sumWeight[3] = {0, 0, 0};
            int validSamples = 0;
            for (int i = 0; i < kSamples; ++i)
            {
                vec3 wi;
                OpenPBR_DiffuseSpecular w;
                float pdf = 0.0f;
                OpenPBR_BsdfLobeType lobe = OpenPBR_BsdfLobeTypeNone;
                ucr_bsdf_sample(prepared, rng.next3(), wi, w, pdf, lobe);
                const vec3 totalW = openpbr_get_sum_of_diffuse_specular(w);
                if (pdf > 0.0f)
                {
                    ++validSamples;
                    sumWeight[0] += totalW.x;
                    sumWeight[1] += totalW.y;
                    sumWeight[2] += totalW.z;

                    if (!(lobe & OpenPBR_BsdfLobeTypeSpecular))
                    {
                        const OpenPBR_DiffuseSpecular ev = ucr_bsdf_eval(prepared, wi);
                        const vec3 f = openpbr_get_sum_of_diffuse_specular(ev);
                        const float p = ucr_bsdf_pdf(prepared, wi);
                        if (p > 1e-6f)
                        {
                            const vec3 ratio = f / p;
                            for (int c = 0; c < 3; ++c)
                            {
                                const double err = std::fabs(double(totalW[c]) - double(ratio[c])) /
                                                   std::max(1.0, double(std::fabs(totalW[c])));
                                worstWeightErr = std::max(worstWeightErr, err);
                            }
                            const double pdfRelErr = std::fabs(double(pdf) - double(p)) / std::max(1.0, double(p));
                            worstWeightErr = std::max(worstWeightErr, pdfRelErr);
                        }
                    }
                }
            }
            const double pValid = double(validSamples) / double(kSamples);
            const double rhoSample = (sumWeight[0] + sumWeight[1] + sumWeight[2]) / (3.0 * double(kSamples));
            maxReflectance = std::max(maxReflectance, rhoSample);
            if (bc.expectUnitFurnace)
                worstFurnaceErr = std::max(worstFurnaceErr, std::fabs(rhoSample - 1.0));

            // 2. Importance-sampled spherical integration of pdf and eval over S^2 using a
            //    3-component analytic proposal (uniform sphere + power-cosine lobes around the
            //    specular reflection and refraction axes) so sharp rough=0.1 peaks integrate
            //    accurately with low variance.
            if (!bc.hasDelta)
            {
                const vec3 reflDir = normalize(vec3(-wo.x, -wo.y, wo.z));
                // Refracted direction for IOR = 1 / specular_ior (or straight through for thin-walled).
                vec3 refrDir = -wo;
                if (!bc.inputs.geometry_thin_walled && bc.inputs.specular_ior > 1.0f)
                {
                    const float eta = 1.0f / bc.inputs.specular_ior;
                    const float sin2T = eta * eta * std::max(0.0f, 1.0f - wo.z * wo.z);
                    if (sin2T < 1.0f)
                        refrDir = normalize(vec3(-eta * wo.x, -eta * wo.y, -std::sqrt(1.0f - sin2T)));
                }
                const float rEff = std::max(0.05f, bc.inputs.specular_roughness);
                const float powerCore = std::min(8000.0f, 1.0f / (rEff * rEff * rEff * rEff));
                const float powerTail = std::min(100.0f, powerCore * 0.1f + 4.0f);
                const float wUnif = 0.40f, wCore = 0.20f, wTail = 0.20f, wRefr = 0.20f;
                const float inv4Pi = 1.0f / (4.0f * 3.14159265358979323846f);

                double sumPdf = 0.0;
                double sumEval = 0.0;
                for (int i = 0; i < kUniformSamples; ++i)
                {
                    const float pick = rng.next();
                    const float u0 = rng.next(), u1 = rng.next();
                    vec3 wi;
                    if (pick < wUnif)
                        wi = uniformSphere(u0, u1);
                    else if (pick < wUnif + wCore)
                        wi = samplePowerCos(reflDir, powerCore, u0, u1);
                    else if (pick < wUnif + wCore + wTail)
                        wi = samplePowerCos(reflDir, powerTail, u0, u1);
                    else
                        wi = samplePowerCos(refrDir, powerCore, u0, u1);
                    const double q = double(wUnif * inv4Pi) +
                                     double(wCore * pdfPowerCos(wi, reflDir, powerCore)) +
                                     double(wTail * pdfPowerCos(wi, reflDir, powerTail)) +
                                     double(wRefr * pdfPowerCos(wi, refrDir, powerCore));
                    sumPdf += double(ucr_bsdf_pdf(prepared, wi)) / q;
                    const vec3 ev = openpbr_get_sum_of_diffuse_specular(ucr_bsdf_eval(prepared, wi));
                    sumEval += ((double(ev.x) + double(ev.y) + double(ev.z)) / 3.0) / q;
                }
                const double pdfInt = sumPdf / double(kUniformSamples);
                const double rhoEval = sumEval / double(kUniformSamples);
                worstPdfIntErr = std::max(worstPdfIntErr, std::fabs(pdfInt - pValid));
                worstEvalVsSampleErr = std::max(worstEvalVsSampleErr, std::fabs(rhoEval - rhoSample));
            }
        }

        const double mcTol = 0.025;

        check(worstWeightErr < 1e-3,
              which + bc.name + " sample == eval/pdf (err=" + std::to_string(worstWeightErr) + ")");
        check(worstPdfIntErr < mcTol,
              which + bc.name + " pdf integrates to pValid (err=" + std::to_string(worstPdfIntErr) + ")");
        check(worstEvalVsSampleErr < mcTol,
              which + bc.name + " eval matches sample (err=" + std::to_string(worstEvalVsSampleErr) + ")");
        check(maxReflectance <= 1.03,
              which + bc.name + " energy conserving (max rho=" + std::to_string(maxReflectance) + ")");
        if (bc.expectUnitFurnace)
            check(worstFurnaceErr < 0.03,
                  which + bc.name + " direct white furnace == 1 (err=" + std::to_string(worstFurnaceErr) + ")");
    }
}

// The fast BSDF against the reference one, number for number: the fast one is the reference's
// formulas without the lobes a material lacks, and those add nothing. So what it prepares, values,
// pdfs and samples are to be the reference's exactly, and where they are not, it has gone its own
// way: after a change to it, or after an update of the reference that it has not followed.
bool sameFloat(float a, float b)
{
    return a == b || (a != a && b != b);
}

bool sameVec(const vec3& a, const vec3& b)
{
    return sameFloat(a.x, b.x) && sameFloat(a.y, b.y) && sameFloat(a.z, b.z);
}

// A material with every part there, gone or between, a third of the time each.
OpenPBR_ResolvedInputs randomInputs(Rng& rng)
{
    auto weight = [&rng] {
        const float pick = rng.next(), value = rng.next();
        return pick < 0.34f ? 0.0f : (pick < 0.67f ? 1.0f : value);
    };
    auto colour = [&rng] {
        const float pick = rng.next();
        const vec3 value = rng.next3();
        return pick < 0.1f ? vec3(0.0f) : (pick < 0.3f ? vec3(1.0f) : value);
    };
    auto sometimes = [&rng](float most) {
        const float pick = rng.next(), value = rng.next();
        return pick < 0.5f ? 0.0f : value * most;
    };
    OpenPBR_ResolvedInputs in = openpbr_make_default_resolved_inputs();
    in.base_weight = weight();
    in.base_color = colour();
    in.base_diffuse_roughness = rng.next();
    in.base_metalness = weight();
    in.subsurface_weight = weight();
    in.subsurface_color = colour();
    in.subsurface_radius = 0.05f + rng.next();
    in.subsurface_scatter_anisotropy = rng.next() * 1.6f - 0.8f;
    in.specular_weight = weight();
    in.specular_color = colour();
    in.specular_roughness = rng.next();
    in.specular_roughness_anisotropy = sometimes(1.0f);
    in.specular_ior = 1.05f + 1.5f * rng.next();
    in.coat_weight = weight();
    in.coat_color = colour();
    in.coat_roughness = rng.next();
    in.coat_roughness_anisotropy = sometimes(1.0f);
    in.coat_ior = 1.2f + rng.next();
    in.coat_darkening = rng.next();
    in.fuzz_weight = weight();
    in.fuzz_color = colour();
    in.fuzz_roughness = rng.next();
    in.transmission_weight = weight();
    in.transmission_color = colour();
    in.transmission_depth = sometimes(2.0f);
    const float scatters = rng.next();
    const vec3 scatter = rng.next3();
    in.transmission_scatter = scatters < 0.5f ? vec3(0.0f) : scatter;
    in.transmission_scatter_anisotropy = rng.next() * 1.6f - 0.8f;
    in.transmission_dispersion_scale = sometimes(1.0f);
    in.transmission_dispersion_abbe_number = 10.0f + 50.0f * rng.next();
    in.thin_film_weight = weight();
    in.thin_film_thickness = rng.next();
    in.thin_film_ior = 1.2f + rng.next();
    in.emission_luminance = sometimes(5.0f);
    in.emission_color = colour();
    in.geometry_opacity = 1.0f;
    in.geometry_thin_walled = rng.next() < 0.3f;
    in.geometry_basis = openpbr_make_basis(vec3(0, 0, 1), vec3(1, 0, 0), 1.0f);
    in.geometry_coat_basis = in.geometry_basis;
    return in;
}

void runFastAgainstReferenceTests()
{
    std::vector<OpenPBR_ResolvedInputs> materials;
    for (const BsdfCase& bc : directCases())
        materials.push_back(bc.inputs);
    Rng rng;
    for (int i = 0; i < 3000; ++i)
        materials.push_back(randomInputs(rng));

    const int kViews = 4, kDirections = 24;
    size_t compared = 0, different = 0;
    std::string first;
    auto differs = [&](size_t material, const char* what) {
        if (different++ == 0)
            first = std::string(what) + " of material " + std::to_string(material);
    };
    for (size_t m = 0; m < materials.size(); ++m)
    {
        for (int v = 0; v < kViews; ++v)
        {
            // From anywhere, the back too, with the throughput and the wavelengths of some path.
            const float v0 = rng.next(), v1 = rng.next();
            const vec3 wo = uniformSphere(v0, v1);
            const vec3 throughput = v == 0 ? vec3(1.0f) : rng.next3();
            const vec3 shift = rng.next3();
            const vec3 wavelengths =
                v < 2 ? OpenPBR_BaseRgbWavelengths_nm : OpenPBR_BaseRgbWavelengths_nm + (shift - vec3(0.5f)) * 60.0f;
            const ucr_reference::OpenPBR_PreparedBsdf reference =
                ucr_reference::openpbr_prepare(materials[m], throughput, wavelengths, OpenPBR_VacuumIor, wo);
            const ucr_fast::OpenPBR_PreparedBsdf fast =
                ucr_fast::openpbr_prepare(materials[m], throughput, wavelengths, OpenPBR_VacuumIor, wo);

            ++compared;
            if (!sameVec(reference.emission, fast.emission))
                differs(m, "emission");
            if (!sameVec(reference.volume.extinction_coefficient, fast.volume.extinction_coefficient) ||
                !sameVec(reference.volume.albedo, fast.volume.albedo) ||
                !sameFloat(reference.volume.anisotropy, fast.volume.anisotropy))
                differs(m, "volume");

            for (int d = 0; d < kDirections; ++d)
            {
                // A sample of each, from the same numbers, then the value and the pdf there and in
                // a direction neither chose.
                const vec3 u = rng.next3();
                vec3 wiR(0.0f), wiF(0.0f);
                OpenPBR_DiffuseSpecular weightR = openpbr_make_zero_diffuse_specular(), weightF = weightR;
                float pdfR = 0.0f, pdfF = 0.0f;
                OpenPBR_BsdfLobeType lobeR = OpenPBR_BsdfLobeTypeNone, lobeF = OpenPBR_BsdfLobeTypeNone;
                ucr_reference::openpbr_sample(reference, u, wiR, weightR, pdfR, lobeR);
                ucr_fast::openpbr_sample(fast, u, wiF, weightF, pdfF, lobeF);
                ++compared;
                if (!sameFloat(pdfR, pdfF) || lobeR != lobeF || (pdfR > 0.0f && !sameVec(wiR, wiF)) ||
                    (pdfR > 0.0f && (!sameVec(weightR.diffuse, weightF.diffuse) || !sameVec(weightR.specular, weightF.specular))))
                    differs(m, "sample");

                const float d0 = rng.next(), d1 = rng.next();
                const vec3 other = uniformSphere(d0, d1);
                for (const vec3& wi : {pdfR > 0.0f ? wiR : other, other})
                {
                    const OpenPBR_DiffuseSpecular valueR = ucr_reference::openpbr_eval(reference, wi);
                    const OpenPBR_DiffuseSpecular valueF = ucr_fast::openpbr_eval(fast, wi);
                    ++compared;
                    if (!sameVec(valueR.diffuse, valueF.diffuse) || !sameVec(valueR.specular, valueF.specular))
                        differs(m, "value");
                    ++compared;
                    if (!sameFloat(ucr_reference::openpbr_pdf(reference, wi), ucr_fast::openpbr_pdf(fast, wi)))
                        differs(m, "pdf");
                }
            }
        }
    }
    check(different == 0, "fast bsdf is the reference bsdf in " + std::to_string(compared) + " comparisons over " +
                              std::to_string(materials.size()) + " materials (" + std::to_string(different) +
                              " differ" + (first.empty() ? "" : ", first the " + first) + ")");
}

UsdStageRefPtr makeFurnaceStage(const std::string& shaderId,
                                const std::vector<std::pair<std::string, VtValue>>& params,
                                bool addFeatureActivator = false)
{
    UsdStageRefPtr stage = UsdStage::CreateInMemory();

    // Uniform white dome light (L = 1 everywhere).
    UsdLuxDomeLight dome = UsdLuxDomeLight::Define(stage, SdfPath("/Dome"));
    dome.CreateIntensityAttr().Set(1.0f);
    dome.CreateColorAttr().Set(GfVec3f(1.0f, 1.0f, 1.0f));

    // Target sphere at origin.
    UsdGeomSphere sphere = UsdGeomSphere::Define(stage, SdfPath("/Sphere"));
    sphere.CreateRadiusAttr().Set(1.0);

    UsdShadeMaterial mat = UsdShadeMaterial::Define(stage, SdfPath("/Mat"));
    UsdShadeShader shader = UsdShadeShader::Define(stage, SdfPath("/Mat/Shader"));
    shader.CreateIdAttr().Set(TfToken(shaderId));
    for (const auto& [name, val] : params)
    {
        if (val.IsHolding<float>())
            shader.CreateInput(TfToken(name), SdfValueTypeNames->Float).Set(val.UncheckedGet<float>());
        else if (val.IsHolding<int>())
            shader.CreateInput(TfToken(name), SdfValueTypeNames->Int).Set(val.UncheckedGet<int>());
        else if (val.IsHolding<bool>())
            shader.CreateInput(TfToken(name), SdfValueTypeNames->Bool).Set(val.UncheckedGet<bool>());
        else if (val.IsHolding<GfVec3f>())
            shader.CreateInput(TfToken(name), SdfValueTypeNames->Color3f).Set(val.UncheckedGet<GfVec3f>());
    }
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), TfToken("out"));
    if (shaderId == "UsdPreviewSurface")
        mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), TfToken("surface"));
    UsdShadeMaterialBindingAPI::Apply(sphere.GetPrim()).Bind(mat);

    if (addFeatureActivator)
    {
        // A tiny sphere far behind the camera that activates all OpenPBR feature constants
        // (coat, fuzz, metallic, translucency, dispersion) without shadowing or affecting the
        // front sphere.
        UsdGeomSphere hidden = UsdGeomSphere::Define(stage, SdfPath("/FeatureActivator"));
        hidden.CreateRadiusAttr().Set(0.01);
        hidden.AddTranslateOp().Set(GfVec3d(0.0, 0.0, 50.0));
        UsdShadeMaterial fmat = UsdShadeMaterial::Define(stage, SdfPath("/FeatureMat"));
        UsdShadeShader fsh = UsdShadeShader::Define(stage, SdfPath("/FeatureMat/Shader"));
        fsh.CreateIdAttr().Set(TfToken("ND_open_pbr_surface_surfaceshader"));
        fsh.CreateInput(TfToken("base_metalness"), SdfValueTypeNames->Float).Set(0.5f);
        fsh.CreateInput(TfToken("coat_weight"), SdfValueTypeNames->Float).Set(0.5f);
        fsh.CreateInput(TfToken("fuzz_weight"), SdfValueTypeNames->Float).Set(0.5f);
        fsh.CreateInput(TfToken("transmission_weight"), SdfValueTypeNames->Float).Set(0.5f);
        fsh.CreateInput(TfToken("transmission_dispersion_scale"), SdfValueTypeNames->Float).Set(0.5f);
        fsh.CreateInput(TfToken("thin_film_weight"), SdfValueTypeNames->Float).Set(0.5f);
        fmat.CreateSurfaceOutput().ConnectToSource(fsh.ConnectableAPI(), TfToken("out"));
        UsdShadeMaterialBindingAPI::Apply(hidden.GetPrim()).Bind(fmat);
    }

    return stage;
}

double renderSphereMean(UsdStageRefPtr stage, int samples, Image* outColor = nullptr, const char* bsdf = nullptr,
                        std::string* renderedBy = nullptr)
{
    Viewport vp(stage, GfVec3d(0, 0, 4), samples, {});
    if (bsdf)
        vp.set("ucr:bsdf", VtValue(std::string(bsdf)));
    vp.set("ucr:clampIndirect", VtValue(0.0f));
    vp.set("ucr:glossyFilter", VtValue(0.0f));
    vp.set("ucr:maxBounces", VtValue(16));
    auto frame = vp.at(2);
    const Image& color = frame.at("color");
    if (outColor)
        *outColor = color;
    if (renderedBy)
        *renderedBy = vp.backend();
    // Sample central 32x32 disk inside the sphere silhouette (away from edges).
    double sum = 0.0;
    size_t count = 0;
    const int cx = kSize / 2, cy = kSize / 2;
    for (int y = cy - 16; y <= cy + 16; ++y)
        for (int x = cx - 16; x <= cx + 16; ++x)
        {
            const size_t p = size_t(y * kSize + x) * 4;
            for (int c = 0; c < 3; ++c)
                sum += double(color[p + c]);
            count += 3;
        }
    return count ? sum / double(count) : 0.0;
}

void runRenderedFurnaceTests()
{
    struct RenderedCase
    {
        const char* name;
        const char* shaderId;
        std::vector<std::pair<std::string, VtValue>> params;
        double expected;
        double tol;
    };

    const GfVec3f white(1.0f, 1.0f, 1.0f);
    std::vector<RenderedCase> cases = {
        {"openpbr_lambert", "ND_open_pbr_surface_surfaceshader",
         {{"base_color", VtValue(white)}, {"specular_weight", VtValue(0.0f)}}, 1.0, 0.02},
        {"openpbr_dielectric", "ND_open_pbr_surface_surfaceshader",
         {{"base_color", VtValue(white)}, {"specular_color", VtValue(white)}, {"specular_roughness", VtValue(0.3f)}}, 1.0, 0.02},
        {"openpbr_metal", "ND_open_pbr_surface_surfaceshader",
         {{"base_color", VtValue(white)}, {"specular_color", VtValue(white)}, {"base_metalness", VtValue(1.0f)},
          {"specular_roughness", VtValue(0.35f)}}, 1.0, 0.02},
        {"openpbr_clearcoat", "ND_open_pbr_surface_surfaceshader",
         {{"base_color", VtValue(white)}, {"specular_color", VtValue(white)},
          {"coat_weight", VtValue(1.0f)}, {"coat_color", VtValue(white)},
          {"coat_roughness", VtValue(0.2f)}, {"coat_darkening", VtValue(0.0f)}}, 0.905, 0.03},
        {"openpbr_fuzz", "ND_open_pbr_surface_surfaceshader",
         {{"base_color", VtValue(white)}, {"specular_weight", VtValue(0.0f)},
          {"fuzz_weight", VtValue(1.0f)}, {"fuzz_color", VtValue(white)}, {"fuzz_roughness", VtValue(0.5f)}}, 0.885, 0.03},
        {"openpbr_thin_glass", "ND_open_pbr_surface_surfaceshader",
         {{"transmission_weight", VtValue(1.0f)}, {"transmission_color", VtValue(white)},
          {"specular_color", VtValue(white)}, {"specular_roughness", VtValue(0.2f)},
          {"geometry_thin_walled", VtValue(true)}}, 1.0, 0.03},
        {"openpbr_solid_glass", "ND_open_pbr_surface_surfaceshader",
         {{"transmission_weight", VtValue(1.0f)}, {"transmission_color", VtValue(white)},
          {"specular_color", VtValue(white)}, {"specular_roughness", VtValue(0.15f)},
          {"specular_ior", VtValue(1.5f)}}, 1.0, 0.05},
        {"openpbr_dispersive_glass", "ND_open_pbr_surface_surfaceshader",
         {{"transmission_weight", VtValue(1.0f)}, {"transmission_color", VtValue(white)},
          {"specular_color", VtValue(white)}, {"specular_roughness", VtValue(0.05f)},
          {"specular_ior", VtValue(1.65f)}, {"transmission_dispersion_scale", VtValue(1.0f)},
          {"transmission_dispersion_abbe_number", VtValue(15.0f)}}, 1.0, 0.06},
        {"standard_surface_metal", "ND_standard_surface_surfaceshader",
         {{"base", VtValue(1.0f)}, {"base_color", VtValue(white)}, {"specular_color", VtValue(white)},
          {"metalness", VtValue(1.0f)}, {"specular_roughness", VtValue(0.3f)}}, 1.0, 0.02},
        {"usd_preview_diffuse", "UsdPreviewSurface",
         {{"diffuseColor", VtValue(white)}, {"roughness", VtValue(0.4f)}, {"metallic", VtValue(0.0f)}}, 1.0, 0.02},
        {"usd_preview_metal", "UsdPreviewSurface",
         {{"diffuseColor", VtValue(white)}, {"roughness", VtValue(0.3f)}, {"metallic", VtValue(1.0f)}}, 1.0, 0.02},
    };

    for (const RenderedCase& rc : cases)
    {
        const double mean = renderSphereMean(makeFurnaceStage(rc.shaderId, rc.params), 32);
        const double err = std::fabs(mean - rc.expected);
        check(err <= rc.tol,
              std::string("furnace ") + rc.name + ": mean=" + std::to_string(mean) +
              " (expected " + std::to_string(rc.expected) + " +/- " + std::to_string(rc.tol) + ")");
    }
}

void runWavelengthTests()
{
    constexpr int kN = 16384;
    double sum[3] = {0.0, 0.0, 0.0};
    int violetCount = 0;
    int gapCount = 0;
    bool inBounds = true;
    for (int i = 0; i < kN; ++i)
    {
        const float u = (float(i) + 0.5f) / float(kN);
        const vec3 w = ucr_sample_rgb_wavelengths(u, u, u);
        for (int c = 0; c < 3; ++c)
        {
            if (w[c] < 380.0f || w[c] > 740.0f)
                inBounds = false;
            sum[c] += double(w[c]);
        }
        if (w.x < 462.0f)
            ++violetCount;
        else if (w.x < 550.0f)
            ++gapCount;
    }
    const double meanR = sum[0] / double(kN);
    const double meanG = sum[1] / double(kN);
    const double meanB = sum[2] / double(kN);
    const double violetShare = double(violetCount) / double(kN);

    check(inBounds, "wavelengths stay in [380, 740] nm");
    check(gapCount == 0, "red wavelength avoids zero-density green gap (462..550 nm): gapCount=" +
                             std::to_string(gapCount));
    check(std::fabs(violetShare - double(UCR_WAVELENGTH_RED_VIOLET_WEIGHT)) < 0.002,
          "red violet lobe share: " + std::to_string(violetShare));
    check(meanR > 590.0 && meanR < 610.0 && meanG > 532.0 && meanG < 546.0 && meanB > 446.0 && meanB < 460.0,
          "CIE D65 sRGB wavelength means: R=" + std::to_string(meanR) + " G=" + std::to_string(meanG) +
              " B=" + std::to_string(meanB));

    // Dispersive glass with stochastic RGB wavelengths must conserve energy, preserve white balance,
    // and produce a continuous spread of refracted directions (not 3 discrete delta spikes).
    OpenPBR_ResolvedInputs in = baseWhite();
    in.transmission_weight = 1.0f;
    in.specular_roughness = 0.0f;
    in.specular_ior = 1.65f;
    in.transmission_dispersion_scale = 1.0f;
    in.transmission_dispersion_abbe_number = 10.0f;
    in.geometry_thin_walled = false;
    check(openpbr_needs_rgb_wavelengths(in), "openpbr_needs_rgb_wavelengths true for dispersive glass");

    const vec3 wo = normalize(vec3(0.8f, 0.0f, 0.6f));
    Rng rng;
    double channelSum[3] = {0.0, 0.0, 0.0};
    constexpr int kAngleBins = 16;
    int angleHist[kAngleBins] = {};
    constexpr int kSamples = 16384;
    for (int i = 0; i < kSamples; ++i)
    {
        const vec3 lambdaDraws = rng.next3();
        const vec3 lambdas = ucr_sample_rgb_wavelengths(lambdaDraws.x, lambdaDraws.y, lambdaDraws.z);
        const OpenPBR_PreparedBsdf prepared = openpbr_prepare(in, vec3(1.0f), lambdas, OpenPBR_VacuumIor, wo);
        vec3 wi;
        OpenPBR_DiffuseSpecular w;
        float pdf = 0.0f;
        OpenPBR_BsdfLobeType lobe = OpenPBR_BsdfLobeTypeNone;
        openpbr_sample(prepared, rng.next3(), wi, w, pdf, lobe);
        if (pdf > 0.0f)
        {
            const vec3 totalW = openpbr_get_sum_of_diffuse_specular(w);
            for (int c = 0; c < 3; ++c)
                channelSum[c] += double(totalW[c]);
            if (wi.z < 0.0f)
            {
                // Map refracted sin(theta_t) in [0.44, 0.51] across bins to verify continuity.
                const float sinT = std::sqrt(std::max(0.0f, wi.x * wi.x + wi.y * wi.y));
                const int bin = int((sinT - 0.445f) / 0.055f * float(kAngleBins));
                if (bin >= 0 && bin < kAngleBins)
                    ++angleHist[bin];
            }
        }
    }
    const double rhoR = channelSum[0] / double(kSamples);
    const double rhoG = channelSum[1] / double(kSamples);
    const double rhoB = channelSum[2] / double(kSamples);
    int populatedBins = 0;
    for (int b = 0; b < kAngleBins; ++b)
        if (angleHist[b] > 20)
            ++populatedBins;

    check(std::fabs(rhoR - 1.0) < 0.03 && std::fabs(rhoG - 1.0) < 0.03 && std::fabs(rhoB - 1.0) < 0.03,
          "dispersive stochastic furnace white balance: R=" + std::to_string(rhoR) + " G=" + std::to_string(rhoG) +
              " B=" + std::to_string(rhoB));
    check(populatedBins >= 10,
          "dispersive refracted spectrum is continuous across angle bins (got " + std::to_string(populatedBins) +
              "/" + std::to_string(kAngleBins) + ")");
}

void runSpecializationInvarianceTest()
{
    const GfVec3f albedo(0.65f, 0.35f, 0.25f);
    const std::vector<std::pair<std::string, VtValue>> params = {
        {"base_color", VtValue(albedo)},
        {"specular_roughness", VtValue(0.35f)},
    };
    Image imgSpec, imgFull;
    renderSphereMean(makeFurnaceStage("ND_open_pbr_surface_surfaceshader", params, false), 16, &imgSpec);
    renderSphereMean(makeFurnaceStage("ND_open_pbr_surface_surfaceshader", params, true), 16, &imgFull);

    double maxDiff = 0.0;
    const int cx = kSize / 2, cy = kSize / 2;
    for (int y = cy - 16; y <= cy + 16; ++y)
        for (int x = cx - 16; x <= cx + 16; ++x)
        {
            const size_t p = size_t(y * kSize + x) * 4;
            for (int c = 0; c < 3; ++c)
                maxDiff = std::max(maxDiff, double(std::fabs(imgSpec[p + c] - imgFull[p + c])));
        }
    check(maxDiff < 1e-4,
          "specialization invariance (plain vs all UCR_FEATURE_* on): maxDiff=" + std::to_string(maxDiff));
}

void runDirectChiangHairTests()
{
    struct HairCase
    {
        const char* name;
        float ior;
        float vR, sR, vTT, sTT, vTRT, sTRT;
        float cuticleAngle;
        vec3 absorption;
        bool expectUnitFurnace;
    };
    const HairCase cases[] = {
        {"white_smooth", 1.55f, 0.05f, 0.15f, 0.015f, 0.15f, 0.2f, 0.15f, 0.5f, vec3(0.0f), true},
        {"white_rough", 1.55f, 0.35f, 0.55f, 0.10f, 0.55f, 0.8f, 0.55f, 0.5f, vec3(0.0f), true},
        {"white_cuticle_tilt", 1.55f, 0.12f, 0.25f, 0.04f, 0.25f, 0.35f, 0.25f, 0.525f, vec3(0.0f), true},
        {"white_high_ior", 1.8f, 0.15f, 0.30f, 0.05f, 0.30f, 0.45f, 0.30f, 0.48f, vec3(0.0f), true},
        {"blonde_melanin", 1.55f, 0.10f, 0.22f, 0.025f, 0.22f, 0.40f, 0.22f, 0.515f, vec3(0.15f, 0.30f, 0.65f), false},
        {"dark_brown", 1.55f, 0.08f, 0.18f, 0.02f, 0.18f, 0.32f, 0.18f, 0.51f, vec3(0.9f, 1.5f, 2.8f), false},
    };

    const vec3 curveDir = vec3(0.0f, 1.0f, 0.0f);
    const vec3 normals[] = {
        vec3(0.0f, 0.0f, 1.0f),
        normalize(vec3(0.6f, 0.0f, 0.8f)),
        normalize(vec3(-0.85f, 0.0f, 0.52678f)),
    };
    const vec3 views[] = {
        normalize(vec3(0.0f, 0.25f, 0.968f)),
        normalize(vec3(0.2f, -0.6f, 0.7746f)),
    };

    const int kSamples = 16384;
    const int kQuadSamples = 131072;

    for (const HairCase& hc : cases)
    {
        float slots[UCR_SLOT_STORAGE] = {};
        slots[UCR_HAIR_SLOT_TINT_R + 0] = slots[UCR_HAIR_SLOT_TINT_R + 1] = slots[UCR_HAIR_SLOT_TINT_R + 2] = 1.0f;
        slots[UCR_HAIR_SLOT_TINT_TT + 0] = slots[UCR_HAIR_SLOT_TINT_TT + 1] = slots[UCR_HAIR_SLOT_TINT_TT + 2] = 1.0f;
        slots[UCR_HAIR_SLOT_TINT_TRT + 0] = slots[UCR_HAIR_SLOT_TINT_TRT + 1] = slots[UCR_HAIR_SLOT_TINT_TRT + 2] = 1.0f;
        slots[UCR_HAIR_SLOT_IOR] = hc.ior;
        slots[UCR_HAIR_SLOT_ROUGHNESS_R + 0] = hc.vR;
        slots[UCR_HAIR_SLOT_ROUGHNESS_R + 1] = hc.sR;
        slots[UCR_HAIR_SLOT_ROUGHNESS_TT + 0] = hc.vTT;
        slots[UCR_HAIR_SLOT_ROUGHNESS_TT + 1] = hc.sTT;
        slots[UCR_HAIR_SLOT_ROUGHNESS_TRT + 0] = hc.vTRT;
        slots[UCR_HAIR_SLOT_ROUGHNESS_TRT + 1] = hc.sTRT;
        slots[UCR_HAIR_SLOT_CUTICLE_ANGLE] = hc.cuticleAngle;
        slots[UCR_HAIR_SLOT_ABSORPTION + 0] = hc.absorption.x;
        slots[UCR_HAIR_SLOT_ABSORPTION + 1] = hc.absorption.y;
        slots[UCR_HAIR_SLOT_ABSORPTION + 2] = hc.absorption.z;

        double worstWeightErr = 0.0;
        double worstPdfIntErr = 0.0;
        double worstEvalVsSampleErr = 0.0;
        double worstFurnaceErr = 0.0;
        double maxReflectance = 0.0;

        for (const vec3& N : normals)
            for (const vec3& wo : views)
            {
                const UcrChiangHairPrepared hair = ucr_chiang_hair_prepare(slots, N, curveDir, wo);
                Rng rng;
                double sumW[3] = {0, 0, 0};
                for (int i = 0; i < kSamples; ++i)
                {
                    vec3 wi, w;
                    float pdf = 0.0f;
                    ucr_chiang_hair_sample(hair, rng.next3(), wi, w, pdf);
                    if (pdf > 0.0f)
                    {
                        sumW[0] += w.x;
                        sumW[1] += w.y;
                        sumW[2] += w.z;
                        const vec3 f = ucr_chiang_hair_eval(hair, wi);
                        const float p = ucr_chiang_hair_pdf(hair, wi);
                        const vec3 ratio = f / p;
                        for (int c = 0; c < 3; ++c)
                            worstWeightErr = std::max(
                                worstWeightErr,
                                std::fabs(double(w[c]) - double(ratio[c])) / std::max(1.0, std::fabs(double(w[c]))));
                        worstWeightErr =
                            std::max(worstWeightErr, std::fabs(double(pdf) - double(p)) / std::max(1.0, double(p)));
                    }
                }
                const double rhoSample = (sumW[0] + sumW[1] + sumW[2]) / (3.0 * double(kSamples));
                maxReflectance = std::max(maxReflectance, rhoSample);
                if (hc.expectUnitFurnace)
                    worstFurnaceErr = std::max(worstFurnaceErr, std::fabs(rhoSample - 1.0));

                // Uniform spherical quadrature over S^2 (4*pi*mean) for pdf == 1 and eval == rhoSample.
                double sumPdf = 0.0, sumEval = 0.0;
                const double area = 4.0 * 3.14159265358979323846;
                for (int i = 0; i < kQuadSamples; ++i)
                {
                    const float u0 = rng.next(), u1 = rng.next();
                    const vec3 wi = uniformSphere(u0, u1);
                    sumPdf += double(ucr_chiang_hair_pdf(hair, wi));
                    const vec3 ev = ucr_chiang_hair_eval(hair, wi);
                    sumEval += (double(ev.x) + double(ev.y) + double(ev.z)) / 3.0;
                }
                const double pdfInt = area * sumPdf / double(kQuadSamples);
                const double rhoEval = area * sumEval / double(kQuadSamples);
                worstPdfIntErr = std::max(worstPdfIntErr, std::fabs(pdfInt - 1.0));
                worstEvalVsSampleErr = std::max(worstEvalVsSampleErr, std::fabs(rhoEval - rhoSample));
            }

        check(worstWeightErr < 1e-4,
              std::string("chiang_hair ") + hc.name + " sample == eval/pdf (err=" + std::to_string(worstWeightErr) + ")");
        check(worstPdfIntErr < 0.03,
              std::string("chiang_hair ") + hc.name + " pdf integrates to 1 (err=" + std::to_string(worstPdfIntErr) + ")");
        check(worstEvalVsSampleErr < 0.03,
              std::string("chiang_hair ") + hc.name + " eval matches sample (err=" + std::to_string(worstEvalVsSampleErr) + ")");
        check(maxReflectance <= 1.01,
              std::string("chiang_hair ") + hc.name + " energy conserving (max rho=" + std::to_string(maxReflectance) + ")");
        if (hc.expectUnitFurnace)
            check(worstFurnaceErr < 0.015,
                  std::string("chiang_hair ") + hc.name + " direct white furnace == 1 (err=" + std::to_string(worstFurnaceErr) + ")");
    }

    // Cuticle tilt direction test: positive alpha shifts R lobe toward -thetaI and TRT toward +thetaI.
    {
        float slots[UCR_SLOT_STORAGE] = {};
        slots[UCR_HAIR_SLOT_TINT_R + 0] = 1.0f;  // R in red
        slots[UCR_HAIR_SLOT_TINT_TRT + 2] = 1.0f;  // TRT in blue
        slots[UCR_HAIR_SLOT_IOR] = 1.55f;
        slots[UCR_HAIR_SLOT_ROUGHNESS_R + 0] = 0.01f;
        slots[UCR_HAIR_SLOT_ROUGHNESS_R + 1] = 0.1f;
        slots[UCR_HAIR_SLOT_ROUGHNESS_TT + 0] = 0.01f;
        slots[UCR_HAIR_SLOT_ROUGHNESS_TT + 1] = 0.1f;
        slots[UCR_HAIR_SLOT_ROUGHNESS_TRT + 0] = 0.01f;
        slots[UCR_HAIR_SLOT_ROUGHNESS_TRT + 1] = 0.1f;
        slots[UCR_HAIR_SLOT_CUTICLE_ANGLE] = 0.53f;  // alpha = +0.03*pi (~5.4 deg)
        const UcrChiangHairPrepared hair =
            ucr_chiang_hair_prepare(slots, vec3(0, 0, 1), vec3(0, 1, 0), vec3(0, 0, 1));
        const float a = 0.03f * 3.14159265f;
        const vec3 wiNeg = vec3(0.0f, -std::sin(2.0f * a), std::cos(2.0f * a));
        const vec3 wiPos = vec3(0.0f, std::sin(4.0f * a), std::cos(4.0f * a));
        const vec3 evNeg = ucr_chiang_hair_eval(hair, wiNeg);
        const vec3 evPos = ucr_chiang_hair_eval(hair, wiPos);
        check(evNeg.x > 2.0f * evPos.x && evPos.z > 2.0f * evNeg.z,
              "chiang_hair cuticle tilt shifts R and TRT in opposite directions");
    }
}

void runRenderedChiangHairFurnaceTest()
{
    UsdStageRefPtr stage = UsdStage::CreateInMemory();
    UsdLuxDomeLight dome = UsdLuxDomeLight::Define(stage, SdfPath("/Dome"));
    dome.CreateIntensityAttr().Set(1.0f);
    dome.CreateColorAttr().Set(GfVec3f(1.0f, 1.0f, 1.0f));

    // A single thick round hair strand filling the central region, shaded with lossless white Chiang hair.
    UsdGeomBasisCurves curves = UsdGeomBasisCurves::Define(stage, SdfPath("/Hair"));
    curves.CreateTypeAttr().Set(UsdGeomTokens->cubic);
    curves.CreateBasisAttr().Set(UsdGeomTokens->bezier);
    curves.CreateCurveVertexCountsAttr().Set(VtIntArray{4});
    curves.CreatePointsAttr().Set(VtVec3fArray{{0, -2, 0}, {0.15f, -0.7f, 0}, {-0.15f, 0.7f, 0}, {0, 2, 0}});
    curves.CreateWidthsAttr().Set(VtFloatArray{1.4f, 1.4f, 1.4f, 1.4f});

    UsdShadeMaterial mat = UsdShadeMaterial::Define(stage, SdfPath("/HairMat"));
    UsdShadeShader bsdf = UsdShadeShader::Define(stage, SdfPath("/HairMat/Chiang"));
    bsdf.CreateIdAttr().Set(TfToken("ND_chiang_hair_bsdf"));
    bsdf.CreateInput(TfToken("tint_R"), SdfValueTypeNames->Color3f).Set(GfVec3f(1.0f));
    bsdf.CreateInput(TfToken("tint_TT"), SdfValueTypeNames->Color3f).Set(GfVec3f(1.0f));
    bsdf.CreateInput(TfToken("tint_TRT"), SdfValueTypeNames->Color3f).Set(GfVec3f(1.0f));
    bsdf.CreateInput(TfToken("ior"), SdfValueTypeNames->Float).Set(1.55f);
    bsdf.CreateInput(TfToken("roughness_R"), SdfValueTypeNames->Float2).Set(GfVec2f(0.15f, 0.25f));
    bsdf.CreateInput(TfToken("roughness_TT"), SdfValueTypeNames->Float2).Set(GfVec2f(0.08f, 0.25f));
    bsdf.CreateInput(TfToken("roughness_TRT"), SdfValueTypeNames->Float2).Set(GfVec2f(0.30f, 0.25f));
    bsdf.CreateInput(TfToken("cuticle_angle"), SdfValueTypeNames->Float).Set(0.515f);
    bsdf.CreateInput(TfToken("absorption_coefficient"), SdfValueTypeNames->Vector3f).Set(GfVec3f(0.0f));

    UsdShadeShader surf = UsdShadeShader::Define(stage, SdfPath("/HairMat/Surface"));
    surf.CreateIdAttr().Set(TfToken("ND_surface"));
    surf.CreateInput(TfToken("bsdf"), SdfValueTypeNames->Token)
        .ConnectToSource(bsdf.CreateOutput(TfToken("out"), SdfValueTypeNames->Token));
    mat.CreateSurfaceOutput().ConnectToSource(surf.CreateOutput(TfToken("out"), SdfValueTypeNames->Token));
    UsdShadeMaterialBindingAPI::Apply(curves.GetPrim()).Bind(mat);

    Viewport vp(stage, GfVec3d(0, 0, 4), 48, {});
    vp.set("ucr:clampIndirect", VtValue(0.0f));
    vp.set("ucr:glossyFilter", VtValue(0.0f));
    vp.set("ucr:maxBounces", VtValue(12));
    auto frame = vp.at(2);
    const Image& color = frame.at("color");
    double sum = 0.0;
    size_t count = 0;
    const int cx = kSize / 2, cy = kSize / 2;
    for (int y = cy - 12; y <= cy + 12; ++y)
        for (int x = cx - 8; x <= cx + 8; ++x)
        {
            const size_t p = size_t(y * kSize + x) * 4;
            if (color[p + 3] > 0.99f)
            {
                for (int c = 0; c < 3; ++c)
                    sum += double(color[p + c]);
                count += 3;
            }
        }
    const double mean = count ? sum / double(count) : 0.0;
    check(count > 300 && std::fabs(mean - 1.0) <= 0.03,
          "furnace chiang_hair_curve: mean=" + std::to_string(mean) + " (expected 1.0 +/- 0.03)");
}

// And in images: the render setting ucr:bsdf chooses between the two, and an image is the same
// with either. Value for value, so only where a render gives the same image every time: on the
// CPU, and on a GPU that renders with the kernels for the scene from the first sample
// (always: the test was started with --sync for that, as optix_bsdf_sync_test is with
// UCR_OPTIX_SPECIALISE=wait). A GPU that starts with the kernels for every scene and goes on with
// the scene's own when they are compiled gives images that differ in a few paths from run to run,
// whichever BSDF, and on OptiX the fast BSDF is in the scene's kernels alone.
void runRenderedFastAgainstReferenceTest(bool always)
{
    struct RenderedCase
    {
        const char* name;
        std::vector<std::pair<std::string, VtValue>> params;
        bool everyFeature;
    };
    const GfVec3f white(1.0f, 1.0f, 1.0f), albedo(0.65f, 0.35f, 0.25f), tint(0.4f, 0.7f, 0.9f);
    const std::vector<RenderedCase> cases = {
        {"plastic", {{"base_color", VtValue(albedo)}, {"specular_roughness", VtValue(0.35f)}}, false},
        {"metal", {{"base_color", VtValue(albedo)}, {"base_metalness", VtValue(1.0f)}, {"specular_roughness", VtValue(0.3f)}}, false},
        {"half_metal_coat_fuzz",
         {{"base_color", VtValue(albedo)}, {"base_metalness", VtValue(0.5f)}, {"coat_weight", VtValue(0.7f)},
          {"coat_color", VtValue(tint)}, {"fuzz_weight", VtValue(0.5f)}, {"fuzz_color", VtValue(white)}}, false},
        {"solid_glass",
         {{"transmission_weight", VtValue(1.0f)}, {"transmission_color", VtValue(tint)}, {"specular_roughness", VtValue(0.15f)}}, false},
        {"dispersive_glass",
         {{"transmission_weight", VtValue(1.0f)}, {"specular_roughness", VtValue(0.05f)}, {"specular_ior", VtValue(1.65f)},
          {"transmission_dispersion_scale", VtValue(1.0f)}, {"transmission_dispersion_abbe_number", VtValue(15.0f)}}, false},
        {"subsurface", {{"subsurface_weight", VtValue(1.0f)}, {"subsurface_color", VtValue(albedo)}}, false},
        {"thin_glass",
         {{"transmission_weight", VtValue(1.0f)}, {"transmission_color", VtValue(tint)}, {"specular_roughness", VtValue(0.2f)},
          {"geometry_thin_walled", VtValue(true)}}, false},
        {"thin_subsurface",
         {{"subsurface_weight", VtValue(0.8f)}, {"subsurface_color", VtValue(albedo)}, {"base_color", VtValue(tint)},
          {"geometry_thin_walled", VtValue(true)}}, false},
        {"plastic_among_every_feature", {{"base_color", VtValue(albedo)}, {"specular_roughness", VtValue(0.35f)}}, true},
    };
    for (const RenderedCase& rc : cases)
    {
        Image reference, fast;
        std::string backend;
        renderSphereMean(makeFurnaceStage("ND_open_pbr_surface_surfaceshader", rc.params, rc.everyFeature), 16, &reference,
                         "reference", &backend);
        if (!always && backend != "cpu")
        {
            std::printf("images with ucr:bsdf=fast are not compared on the %s backend without --sync\n", backend.c_str());
            return;
        }
        renderSphereMean(makeFurnaceStage("ND_open_pbr_surface_surfaceshader", rc.params, rc.everyFeature), 16, &fast,
                         "fast");
        size_t different = 0;
        double lit = 0.0;
        for (size_t i = 0; i < reference.size() && i < fast.size(); ++i)
        {
            different += sameFloat(reference[i], fast[i]) ? 0 : 1;
            lit += double(reference[i]);
        }
        check(reference.size() == fast.size() && !reference.empty() && lit > 0.0 && different == 0,
              std::string("image with ucr:bsdf=fast is the one with reference: ") + rc.name + " (" +
                  std::to_string(different) + " of " + std::to_string(reference.size()) + " values differ)");
    }
}

}  // namespace

// bsdf_test [--sync]: everything, or what holds the fast BSDF to the reference one alone.
int main(int argc, char** argv)
{
    const bool syncOnly = argc > 1 && std::strcmp(argv[1], "--sync") == 0;
    runFastAgainstReferenceTests();
    runRenderedFastAgainstReferenceTest(syncOnly);
    if (!syncOnly)
    {
        runDirectBsdfTests(false);
        runDirectBsdfTests(true);
        runWavelengthTests();
        runDirectChiangHairTests();
        runRenderedFurnaceTests();
        runRenderedChiangHairFurnaceTest();
        runSpecializationInvarianceTest();
    }
    return failures == 0 ? 0 : 1;
}

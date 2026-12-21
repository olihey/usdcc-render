// Comprehensive CPU vs GPU backend parity suite, the GPU backend Metal or, with
// UCR_PARITY_BACKEND=optix, OptiX (where "Metal" is written below, read either):
//  1. Reference USD scenes (same seed: pixel agreement + image mean).
//  2. All AOVs (color, depth, normal, albedo, primId, instanceId, elementId, diffuse, specular,
//     custom LPE, Cryptomatte) compared directly between Metal and CPU.
//  3. Backend-specific paths: Embree vs Metal HWRT curves & points, motion blur, depth of field,
//     textures + address modes + ACEScg working color space, fireflyReweight, adaptive sampling
//     (noiseThreshold + sampleCount), and OpenVDB volumes (when built with OpenVDB).
//  4. Paired-tile statistical equivalence (tile-mean RMS + Welch/paired z-score) for stochastic
//     / high-variance paths alongside tight per-pixel checks for deterministic paths.
#include "viewport.h"

#include <pxr/base/gf/vec2f.h>
#include <pxr/imaging/hd/tokens.h>
#include <pxr/imaging/hio/image.h>
#include <pxr/usd/usdGeom/basisCurves.h>
#include <pxr/usd/usdGeom/points.h>
#include <pxr/usd/usdGeom/xformCommonAPI.h>
#include <pxr/usd/usdLux/distantLight.h>
#include <pxr/usd/usdLux/domeLight.h>
#include <pxr/usd/usdShade/material.h>
#include <pxr/usd/usdShade/materialBindingAPI.h>
#include <pxr/usd/usdShade/shader.h>
#ifdef UCR_HAS_OPENVDB
#include <openvdb/openvdb.h>
#include <pxr/usd/usdVol/openVDBAsset.h>
#include <pxr/usd/usdVol/volume.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <map>
#include <string>
#include "platform.h"
#include <vector>

namespace {

// The backend compared with the CPU.
const std::string& gpuBackend()
{
    static const std::string name = [] {
        const char* value = std::getenv("UCR_PARITY_BACKEND");
        return std::string(value && *value ? value : "metal");
    }();
    return name;
}

std::vector<std::string> gTempFiles;

std::string tempPath(const std::string& name)
{
    const std::string p =
        (std::filesystem::temp_directory_path() / ("ucr_cpu_parity_" + std::to_string(ucrProcessId()) + "_" + name)).string();
    gTempFiles.push_back(p);
    return p;
}

void cleanupTempFiles()
{
    for (const std::string& p : gTempFiles)
        std::filesystem::remove(p);
}

struct Stats
{
    double relMean = 0.0;      // |meanA - meanB| / max(|meanA|, |meanB|, 1e-6)
    double apart = 0.0;        // share of pixels differing by > 5%
    double tileRelRms = 0.0;   // RMS of 16x16 tile-mean diffs relative to mean signal
    double pairedZ = 0.0;      // |mean(d_t)| / SE(d_t) across active 16x16 tiles
    double absMeanDiff = 0.0;  // |meanA - meanB|
    double meanA = 0.0;
    double meanB = 0.0;
};

Stats compareColor(const Image& a, const Image& b, int channels = 3)
{
    Stats s;
    const size_t pixels = a.size() / 4;
    double sumA = 0.0, sumB = 0.0;
    size_t off = 0;
    for (size_t p = 0; p < pixels; ++p)
    {
        bool apart = false;
        for (int c = 0; c < channels; ++c)
        {
            const double x = a[p * 4 + size_t(c)], y = b[p * 4 + size_t(c)];
            sumA += x;
            sumB += y;
            apart = apart || !(std::abs(x - y) <= 0.05 * std::max({std::abs(x), std::abs(y), 0.02}));
        }
        off += apart ? 1 : 0;
    }
    const double denom = double(pixels) * double(channels);
    s.meanA = sumA / denom;
    s.meanB = sumB / denom;
    s.absMeanDiff = std::abs(s.meanA - s.meanB);
    s.relMean = s.absMeanDiff / std::max({std::abs(s.meanA), std::abs(s.meanB), 1e-6});
    s.apart = double(off) / double(pixels);

    // 16x16 tile statistical analysis (paired tile mean differences across the frame).
    constexpr int kTile = 16;
    const int tilesX = kSize / kTile, tilesY = kSize / kTile;
    std::vector<double> diffs;
    diffs.reserve(size_t(tilesX * tilesY));
    double tileSq = 0.0;
    for (int ty = 0; ty < tilesY; ++ty)
        for (int tx = 0; tx < tilesX; ++tx)
        {
            double ta = 0.0, tb = 0.0;
            for (int y = ty * kTile; y < (ty + 1) * kTile; ++y)
                for (int x = tx * kTile; x < (tx + 1) * kTile; ++x)
                {
                    const size_t p = size_t(y * kSize + x);
                    for (int c = 0; c < channels; ++c)
                    {
                        ta += a[p * 4 + size_t(c)];
                        tb += b[p * 4 + size_t(c)];
                    }
                }
            const double n = double(kTile * kTile * channels);
            const double d = (ta - tb) / n;
            diffs.push_back(d);
            tileSq += d * d;
        }
    const double tileRms = std::sqrt(tileSq / double(diffs.size()));
    const double signal = std::max({std::abs(s.meanA), std::abs(s.meanB), 0.05});
    s.tileRelRms = tileRms / signal;

    double dMean = 0.0;
    for (double d : diffs)
        dMean += d;
    dMean /= double(diffs.size());
    double var = 0.0;
    for (double d : diffs)
        var += (d - dMean) * (d - dMean);
    var /= std::max(1.0, double(diffs.size() - 1));
    const double se = std::sqrt(var / double(diffs.size()));
    s.pairedZ = se > 1e-9 ? std::abs(dMean) / se : 0.0;
    return s;
}

void checkStatParity(const std::string& label, const Image& metal, const Image& cpu,
                     double maxRelMean, double maxTileRelRms, double maxPairedZ = 4.0)
{
    const Stats s = compareColor(metal, cpu, 3);
    char text[220];
    std::snprintf(text, sizeof(text),
                  "%s: relMean=%.2f%% tileRelRms=%.2f%% pairedZ=%.2f apart=%.2f%%",
                  label.c_str(), s.relMean * 100.0, s.tileRelRms * 100.0, s.pairedZ, s.apart * 100.0);
    // If the absolute difference is below 1e-3, tiny zero-variance SE should not trip pairedZ.
    const bool zOk = s.absMeanDiff < 1e-3 || s.pairedZ < maxPairedZ;
    check(s.relMean < maxRelMean && s.tileRelRms < maxTileRelRms && zOk, text);
}

void checkIdParity(const std::string& label, const Image& metal, const Image& cpu, double maxMismatch = 0.005)
{
    const size_t pixels = metal.size() / 4;
    size_t diff = 0;
    for (size_t p = 0; p < pixels; ++p)
        if (std::lround(metal[p * 4]) != std::lround(cpu[p * 4]))
            ++diff;
    const double ratio = double(diff) / double(pixels);
    char text[160];
    std::snprintf(text, sizeof(text), "%s: %.3f%% id pixels differ", label.c_str(), ratio * 100.0);
    check(ratio < maxMismatch, text);
}

void checkDepthParity(const std::string& label, const Image& metal, const Image& cpu)
{
    const size_t pixels = metal.size() / 4;
    double absSum = 0.0;
    size_t distant = 0;
    for (size_t p = 0; p < pixels; ++p)
    {
        const double d = std::abs(double(metal[p * 4]) - double(cpu[p * 4]));
        absSum += d;
        if (d > 1e-2)
            ++distant;
    }
    const double meanAbs = absSum / double(pixels);
    const double farRatio = double(distant) / double(pixels);
    char text[160];
    std::snprintf(text, sizeof(text), "%s: meanAbs=%.5f, %.3f%% > 0.01", label.c_str(), meanAbs, farRatio * 100.0);
    check(meanAbs < 2e-3 && farRatio < 0.01, text);
}

void checkCryptoParity(const std::string& label, const Image& metal, const Image& cpu)
{
    const size_t pixels = metal.size() / 4;
    size_t covered = 0, idMismatch = 0;
    double covSumM = 0.0, covSumC = 0.0;
    for (size_t p = 0; p < pixels; ++p)
    {
        const float covM = metal[p * 4 + 1], covC = cpu[p * 4 + 1];
        covSumM += covM;
        covSumC += covC;
        if (covM > 0.5f && covC > 0.5f)
        {
            ++covered;
            uint32_t idM = 0, idC = 0;
            std::memcpy(&idM, &metal[p * 4 + 0], 4);
            std::memcpy(&idC, &cpu[p * 4 + 0], 4);
            if (idM != idC)
                ++idMismatch;
        }
    }
    const double mismatch = covered > 0 ? double(idMismatch) / double(covered) : 1.0;
    const double covRel = std::abs(covSumM - covSumC) / std::max({covSumM, covSumC, 1e-6});
    char text[180];
    std::snprintf(text, sizeof(text), "%s: %.3f%% rank0 id mismatch (covered=%zu), covRel=%.3f%%",
                  label.c_str(), mismatch * 100.0, covered, covRel * 100.0);
    check(covered > 100 && mismatch < 0.01 && covRel < 0.01, text);
}

using RenderSetup = std::function<void(Viewport&)>;
using StageBuilder = std::function<UsdStageRefPtr()>;

std::pair<std::map<std::string, Image>, std::map<std::string, Image>>
renderPair(const StageBuilder& makeStage, const GfVec3d& eye, int samples, const TfTokenVector& extraAovs = {},
           const RenderSetup& setup = {}, UsdTimeCode time = UsdTimeCode::Default())
{
    std::map<std::string, Image> out[2];
    for (int i = 0; i < 2; ++i)
    {
        UsdStageRefPtr stage = makeStage();
        Viewport view(stage, eye, samples, extraAovs);
        view.set("ucr:backend", VtValue(i == 0 ? gpuBackend() : std::string("cpu")));
        if (setup)
            setup(view);
        out[i] = view.at(0, time);
    }
    return {std::move(out[0]), std::move(out[1])};
}

// ================================================================================================
// 1. Existing USD scene parity (with paired-tile stats on path guiding)
// ================================================================================================
void testSceneParity(const std::string& scenes)
{
    struct Case
    {
        const char* name;
        const char* file;
        GfVec3d eye;
        bool guiding;
    };
    const Case cases[] = {
        {"features", "m1_features.usda", {3, 2.5, 5}, false},
        {"materials", "m2_materials.usda", {0, 4, 12}, false},
        {"patterns", "m2_patterns.usda", {0, 4, 12}, false},
        {"lights", "m3_lights.usda", {0, 4, 12}, false},
        {"products", "m5_products.usda", {3, 2.5, 5}, false},
        {"guided", "guiding_room.usda", {1.5, 1, 1.5}, true},
    };
    for (const Case& c : cases)
    {
        std::map<std::string, Image> images[2];
        double seconds[2];
        for (int i = 0; i < 2; ++i)
        {
            const UsdStageRefPtr stage = UsdStage::Open(scenes + "/" + c.file);
            stage->SetEditTarget(stage->GetSessionLayer());
            Viewport view(stage, c.eye, 32, {});
            view.set("ucr:backend", VtValue(i == 0 ? gpuBackend() : std::string("cpu")));
            view.set("ucr:pathGuiding", VtValue(c.guiding));
            const auto start = std::chrono::steady_clock::now();
            images[i] = view.at(0);
            seconds[i] = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        }
        const std::string name = c.name;
        std::printf("%s: %s %.2f s, CPU %.2f s\n", c.name, gpuBackend().c_str(), seconds[0], seconds[1]);
        double light = 0.0;
        for (const float v : images[0]["color"])
            light += v;
        check(light > 0.0, name + ": there is something to see");
        for (const auto& [aov, metal] : images[0])
        {
            const Stats d = compareColor(metal, images[1][aov]);
            char text[200];
            std::snprintf(text, sizeof(text),
                          "%s, %s: relMean=%.2f%% apart=%.2f%% tileRelRms=%.2f%%",
                          c.name, aov.c_str(), d.relMean * 100.0, d.apart * 100.0, d.tileRelRms * 100.0);
            if (c.guiding && aov == "color")
                check(d.relMean < 0.03 && d.tileRelRms < 0.12, text);
            else
                check(d.relMean < 0.01 && d.apart < 0.03, text);
        }
    }
}

// ================================================================================================
// 2. Full AOV parity: depth, normal, albedo, primId, instanceId, elementId, diffuse, specular,
//    custom LPE, Cryptomatte
// ================================================================================================
void testAllAovsParity(const std::string& scenes)
{
    const TfTokenVector extraAovs = {
        HdAovTokens->depth,
        HdAovTokens->primId,
        HdAovTokens->instanceId,
        TfToken("albedo"),
        TfToken("diffuseAlbedo"),
        TfToken("specularAlbedo"),
        TfToken("roughness"),
        TfToken("lpe:C<RD>L"),
        TfToken("lpe:C<RS>L"),
        TfToken("cryptoObject00"),
    };
    auto [metal, cpu] = renderPair(
        [&] {
            UsdStageRefPtr stage = UsdStage::Open(scenes + "/m5_products.usda");
            stage->SetEditTarget(stage->GetSessionLayer());
            return stage;
        },
        GfVec3d(3, 2.5, 5), 32, extraAovs);

    checkStatParity("aovs/color", metal["color"], cpu["color"], 0.01, 0.03);
    checkDepthParity("aovs/depth", metal["depth"], cpu["depth"]);
    checkIdParity("aovs/primId", metal["primId"], cpu["primId"]);
    checkIdParity("aovs/instanceId", metal["instanceId"], cpu["instanceId"]);
    checkIdParity("aovs/elementId", metal["elementId"], cpu["elementId"]);
    checkStatParity("aovs/normal", metal["normal"], cpu["normal"], 0.015, 0.03);
    checkStatParity("aovs/albedo", metal["albedo"], cpu["albedo"], 0.01, 0.03);
    checkStatParity("aovs/diffuseAlbedo", metal["diffuseAlbedo"], cpu["diffuseAlbedo"], 0.01, 0.03);
    checkStatParity("aovs/specularAlbedo", metal["specularAlbedo"], cpu["specularAlbedo"], 0.01, 0.03);
    checkStatParity("aovs/roughness", metal["roughness"], cpu["roughness"], 0.01, 0.03);
    checkStatParity("aovs/lpe_C<RD>L", metal["lpe:C<RD>L"], cpu["lpe:C<RD>L"], 0.015, 0.04);
    checkStatParity("aovs/lpe_C<RS>L", metal["lpe:C<RS>L"], cpu["lpe:C<RS>L"], 0.03, 0.08);
    checkCryptoParity("aovs/cryptoObject00", metal["cryptoObject00"], cpu["cryptoObject00"]);
}

// ================================================================================================
// 3. Curves & points parity (Embree curves/spheres vs Metal HWRT curves/spheres)
// ================================================================================================
void testCurvesAndPointsParity()
{
    auto makeStage = [] {
        UsdStageRefPtr stage = UsdStage::CreateInMemory();
        UsdLuxDomeLight dome = UsdLuxDomeLight::Define(stage, SdfPath("/Dome"));
        dome.CreateIntensityAttr().Set(0.4f);
        UsdLuxDistantLight sun = UsdLuxDistantLight::Define(stage, SdfPath("/Sun"));
        sun.CreateIntensityAttr().Set(2.5f);
        UsdGeomXformCommonAPI(sun).SetRotate(GfVec3f(-35.0f, 25.0f, 0.0f));

        // Cubic Bezier curve with varying width.
        UsdGeomBasisCurves c = UsdGeomBasisCurves::Define(stage, SdfPath("/Curve"));
        c.CreateTypeAttr().Set(UsdGeomTokens->cubic);
        c.CreateBasisAttr().Set(UsdGeomTokens->bezier);
        c.CreateWrapAttr().Set(UsdGeomTokens->nonperiodic);
        c.CreatePointsAttr().Set(VtVec3fArray{{-1.2f, -0.8f, 0.0f}, {-0.4f, 0.9f, 0.4f},
                                              {0.5f, -0.7f, -0.3f}, {1.2f, 0.6f, 0.1f}});
        c.CreateCurveVertexCountsAttr().Set(VtIntArray{4});
        c.CreateWidthsAttr().Set(VtFloatArray{0.18f, 0.28f, 0.22f, 0.14f});
        c.SetWidthsInterpolation(UsdGeomTokens->vertex);
        c.CreateDisplayColorAttr().Set(VtVec3fArray{{0.8f, 0.3f, 0.2f}});

        // Spheres via UsdGeomPoints.
        UsdGeomPoints pts = UsdGeomPoints::Define(stage, SdfPath("/Points"));
        pts.CreatePointsAttr().Set(VtVec3fArray{{-0.8f, 0.6f, 0.2f}, {0.8f, -0.5f, 0.2f}, {0.0f, 0.0f, -0.5f}});
        pts.CreateWidthsAttr().Set(VtFloatArray{0.45f, 0.55f, 0.6f});
        pts.CreateDisplayColorAttr().Set(VtVec3fArray{{0.2f, 0.7f, 0.4f}});
        return stage;
    };

    auto [metal, cpu] = renderPair(makeStage, GfVec3d(0, 0, 6), 32, {HdAovTokens->depth, HdAovTokens->primId});
    checkStatParity("curves_points/color", metal["color"], cpu["color"], 0.015, 0.04);
    checkDepthParity("curves_points/depth", metal["depth"], cpu["depth"]);
    checkIdParity("curves_points/primId", metal["primId"], cpu["primId"], 0.01);
}

// ================================================================================================
// 4. Motion blur parity (Embree motion segments vs Metal primitive/instance motion)
// ================================================================================================
void testMotionBlurParity()
{
    auto makeStage = [] {
        UsdStageRefPtr stage = UsdStage::CreateInMemory();
        stage->SetTimeCodesPerSecond(24);
        UsdLuxDomeLight dome = UsdLuxDomeLight::Define(stage, SdfPath("/Dome"));
        dome.CreateIntensityAttr().Set(0.6f);
        UsdLuxDistantLight sun = UsdLuxDistantLight::Define(stage, SdfPath("/Sun"));
        sun.CreateIntensityAttr().Set(2.0f);

        UsdGeomCamera cam = UsdGeomCamera::Define(stage, SdfPath("/Camera"));
        cam.CreateShutterOpenAttr().Set(-0.25);
        cam.CreateShutterCloseAttr().Set(0.5);

        UsdGeomMesh quad = UsdGeomMesh::Define(stage, SdfPath("/Quad"));
        quad.CreatePointsAttr().Set(VtVec3fArray{{-0.7f, -0.7f, 0}, {0.7f, -0.7f, 0}, {0.7f, 0.7f, 0}, {-0.7f, 0.7f, 0}});
        quad.CreateFaceVertexCountsAttr().Set(VtIntArray{4});
        quad.CreateFaceVertexIndicesAttr().Set(VtIntArray{0, 1, 2, 3});
        quad.CreateSubdivisionSchemeAttr().Set(UsdGeomTokens->none);
        quad.CreateDisplayColorAttr().Set(VtVec3fArray{{0.85f, 0.4f, 0.15f}});
        UsdGeomXformOp op = quad.AddTranslateOp();
        op.Set(GfVec3d(-0.8, 0.0, 0.0), 0.0);
        op.Set(GfVec3d(0.8, 0.2, 0.0), 2.0);
        return stage;
    };

    auto [metal, cpu] = renderPair(makeStage, GfVec3d(0, 0, 7), 64, {}, {}, UsdTimeCode(1.0));
    checkStatParity("motion_blur/color", metal["color"], cpu["color"], 0.02, 0.05);
}

// ================================================================================================
// 5. Depth of field parity (thin-lens aperture sampling)
// ================================================================================================
void testDofParity()
{
    auto makeStage = [] {
        UsdStageRefPtr stage = UsdStage::CreateInMemory();
        UsdLuxDomeLight dome = UsdLuxDomeLight::Define(stage, SdfPath("/Dome"));
        dome.CreateIntensityAttr().Set(0.8f);

        UsdGeomCamera cam = UsdGeomCamera::Define(stage, SdfPath("/Camera"));
        cam.CreateFocalLengthAttr().Set(50.0f);
        cam.CreateFStopAttr().Set(1.8f);
        cam.CreateFocusDistanceAttr().Set(5.0f);

        auto addCard = [&](const char* path, float z, float x, const GfVec3f& col) {
            UsdGeomMesh m = UsdGeomMesh::Define(stage, SdfPath(path));
            const float s = 0.45f;
            m.CreatePointsAttr().Set(VtVec3fArray{{x - s, -s, z}, {x + s, -s, z}, {x + s, s, z}, {x - s, s, z}});
            m.CreateFaceVertexCountsAttr().Set(VtIntArray{4});
            m.CreateFaceVertexIndicesAttr().Set(VtIntArray{0, 1, 2, 3});
            m.CreateSubdivisionSchemeAttr().Set(UsdGeomTokens->none);
            m.CreateDisplayColorAttr().Set(VtVec3fArray{col});
        };
        // Camera at z=7 -> focus plane at z=2; near card at z=4 is strongly defocused.
        addCard("/InFocus", 2.0f, -0.55f, GfVec3f(0.2f, 0.7f, 0.9f));
        addCard("/OutOfFocus", 4.0f, 0.45f, GfVec3f(0.9f, 0.25f, 0.2f));
        return stage;
    };

    auto [metal, cpu] = renderPair(makeStage, GfVec3d(0, 0, 7), 64);
    checkStatParity("dof/color", metal["color"], cpu["color"], 0.02, 0.05);
}

// ================================================================================================
// 6. Textures, address modes & ACEScg working color space parity (CpuTextures vs Metal texture2d)
// ================================================================================================
void testTextureAndAcesParity()
{
    const std::string png = tempPath("checker.png");
    {
        const std::vector<uint8_t> data = {
            240, 30,  20,  255,   20,  220, 40,  255,   30,  60,  235, 255,   230, 210, 30,  255,
            50,  180, 210, 255,   200, 40,  180, 255,   90,  90,  90,  255,   250, 120, 40,  255,
            10,  200, 140, 255,   180, 160, 220, 255,   220, 80,  80,  255,   60,  230, 190, 255,
            150, 50,  240, 255,   245, 245, 245, 255,   25,  110, 55,  255,   190, 130, 20,  255,
        };
        HioImage::StorageSpec spec;
        spec.width = 4;
        spec.height = 4;
        spec.format = HioFormatUNorm8Vec4;
        spec.data = const_cast<uint8_t*>(data.data());
        HioImageSharedPtr img = HioImage::OpenForWriting(png);
        check(img && img->Write(spec), "wrote texture parity png");
    }

    auto makeStage = [&] {
        UsdStageRefPtr stage = UsdStage::CreateInMemory();
        UsdGeomMesh quad = UsdGeomMesh::Define(stage, SdfPath("/Quad"));
        quad.CreatePointsAttr().Set(VtVec3fArray{{-2, -2, 0}, {2, -2, 0}, {2, 2, 0}, {-2, 2, 0}});
        quad.CreateFaceVertexCountsAttr().Set(VtIntArray{4});
        quad.CreateFaceVertexIndicesAttr().Set(VtIntArray{0, 1, 2, 3});
        quad.CreateSubdivisionSchemeAttr().Set(UsdGeomTokens->none);
        UsdGeomPrimvarsAPI(quad)
            .CreatePrimvar(TfToken("st"), SdfValueTypeNames->TexCoord2fArray, UsdGeomTokens->vertex)
            .Set(VtVec2fArray{{-0.6f, -0.4f}, {1.8f, -0.4f}, {1.8f, 1.7f}, {-0.6f, 1.7f}});

        UsdShadeMaterial mat = UsdShadeMaterial::Define(stage, SdfPath("/Mat"));
        UsdShadeShader surf = UsdShadeShader::Define(stage, SdfPath("/Mat/Surf"));
        surf.CreateIdAttr().Set(TfToken("ND_open_pbr_surface_surfaceshader"));
        surf.CreateInput(TfToken("base_weight"), SdfValueTypeNames->Float).Set(0.0f);
        surf.CreateInput(TfToken("specular_weight"), SdfValueTypeNames->Float).Set(0.0f);
        surf.CreateInput(TfToken("emission_luminance"), SdfValueTypeNames->Float).Set(1.0f);

        UsdShadeShader tex = UsdShadeShader::Define(stage, SdfPath("/Mat/Tex"));
        tex.CreateIdAttr().Set(TfToken("ND_image_color3"));
        UsdShadeInput fIn = tex.CreateInput(TfToken("file"), SdfValueTypeNames->Asset);
        fIn.Set(SdfAssetPath(png));
        fIn.GetAttr().SetColorSpace(TfToken("srgb_texture"));
        tex.CreateInput(TfToken("uaddressmode"), SdfValueTypeNames->String).Set(std::string("mirror"));
        tex.CreateInput(TfToken("vaddressmode"), SdfValueTypeNames->String).Set(std::string("periodic"));

        surf.CreateInput(TfToken("emission_color"), SdfValueTypeNames->Color3f)
            .ConnectToSource(tex.CreateOutput(TfToken("out"), SdfValueTypeNames->Color3f));
        mat.CreateSurfaceOutput().ConnectToSource(surf.CreateOutput(TfToken("out"), SdfValueTypeNames->Token));
        UsdShadeMaterialBindingAPI::Apply(quad.GetPrim()).Bind(mat);
        return stage;
    };

    auto [metal, cpu] = renderPair(makeStage, GfVec3d(0, 0, 5), 4, {}, [](Viewport& v) {
        v.set("ucr:renderingColorSpace", VtValue(std::string("lin_ap1_scene")));
    });
    const Stats s = compareColor(metal["color"], cpu["color"]);
    char text[180];
    std::snprintf(text, sizeof(text), "texture_acescg/color: relMean=%.3f%% apart=%.3f%% tileRelRms=%.3f%%",
                  s.relMean * 100.0, s.apart * 100.0, s.tileRelRms * 100.0);
    check(s.relMean < 0.005 && s.apart < 0.01 && s.tileRelRms < 0.01, text);
}

// ================================================================================================
// 7. Firefly re-weighting & adaptive sampling parity
// ================================================================================================
void testFireflyAndAdaptiveParity(const std::string& scenes)
{
    // 7a. fireflyReweight = true on m3_lights.usda
    {
        auto [metal, cpu] = renderPair(
            [&] {
                UsdStageRefPtr stage = UsdStage::Open(scenes + "/m3_lights.usda");
                stage->SetEditTarget(stage->GetSessionLayer());
                return stage;
            },
            GfVec3d(0, 4, 12), 32, {}, [](Viewport& v) { v.set("ucr:fireflyReweight", VtValue(true)); });
        checkStatParity("firefly_reweight/color", metal["color"], cpu["color"], 0.025, 0.08);
    }

    // 7b. Adaptive sampling (noiseThreshold = 0.15, minSamples = 16, maxSamples = 64)
    {
        auto [metal, cpu] = renderPair(
            [&] {
                UsdStageRefPtr stage = UsdStage::Open(scenes + "/m1_features.usda");
                stage->SetEditTarget(stage->GetSessionLayer());
                return stage;
            },
            GfVec3d(3, 2.5, 5), 64, {TfToken("sampleCount")}, [](Viewport& v) {
                v.set("ucr:noiseThreshold", VtValue(0.15f));
                v.set("ucr:minSamples", VtValue(16));
            });
        checkStatParity("adaptive/color", metal["color"], cpu["color"], 0.02, 0.05);

        // Verify both backends actually stopped early and took comparable average sample counts.
        double meanM = 0.0, meanC = 0.0;
        const size_t pixels = metal["sampleCount"].size() / 4;
        for (size_t p = 0; p < pixels; ++p)
        {
            meanM += metal["sampleCount"][p * 4];
            meanC += cpu["sampleCount"][p * 4];
        }
        meanM /= double(pixels);
        meanC /= double(pixels);
        const double relSpp = std::abs(meanM - meanC) / std::max({meanM, meanC, 1.0});
        char text[160];
        std::snprintf(text, sizeof(text), "adaptive/sampleCount: %s=%.1f CPU=%.1f (rel=%.2f%%)",
                      gpuBackend().c_str(), meanM, meanC, relSpp * 100.0);
        check(meanM < 63.5 && meanC < 63.5 && relSpp < 0.05, text);
    }
}

// ================================================================================================
// 8. Volumes parity (OpenVDB heterogeneous scattering + absorption + emission)
// ================================================================================================
#ifdef UCR_HAS_OPENVDB
void testVolumeParity()
{
    openvdb::initialize();
    const std::string vdbPath = tempPath("cube.vdb");
    {
        auto density = openvdb::FloatGrid::create(0.0f);
        density->setName("density");
        auto xform = openvdb::math::Transform::createLinearTransform(0.125);
        xform->postTranslate(openvdb::Vec3d(0.0625));
        density->setTransform(xform);
        density->fill(openvdb::CoordBBox(openvdb::Coord(-8), openvdb::Coord(7)), 1.2f);

        auto glow = openvdb::Vec3SGrid::create(openvdb::Vec3s(0.0f));
        glow->setName("glow");
        glow->setTransform(xform->copy());
        glow->fill(openvdb::CoordBBox(openvdb::Coord(-4), openvdb::Coord(3)), openvdb::Vec3s(0.6f, 0.25f, 0.1f));

        openvdb::io::File file(vdbPath);
        file.write(openvdb::GridPtrVec{density, glow});
        file.close();
    }

    auto makeStage = [&] {
        UsdStageRefPtr stage = UsdStage::CreateInMemory();
        UsdLuxDomeLight dome = UsdLuxDomeLight::Define(stage, SdfPath("/Dome"));
        dome.CreateIntensityAttr().Set(0.2f);
        UsdLuxDistantLight sun = UsdLuxDistantLight::Define(stage, SdfPath("/Sun"));
        sun.CreateIntensityAttr().Set(3.0f);
        UsdGeomXformCommonAPI(sun).SetRotate(GfVec3f(-30.0f, 40.0f, 0.0f));

        UsdVolVolume vol = UsdVolVolume::Define(stage, SdfPath("/Vol"));
        for (const char* name : {"density", "glow"})
        {
            UsdVolOpenVDBAsset a = UsdVolOpenVDBAsset::Define(stage, SdfPath(std::string("/Vol/") + name));
            a.CreateFilePathAttr().Set(SdfAssetPath(vdbPath));
            a.CreateFieldNameAttr().Set(TfToken(name));
            vol.CreateFieldRelationship(TfToken(name), a.GetPath());
        }

        UsdShadeMaterial mat = UsdShadeMaterial::Define(stage, SdfPath("/VolMat"));
        UsdShadeShader rd = UsdShadeShader::Define(stage, SdfPath("/VolMat/Density"));
        rd.CreateIdAttr().Set(TfToken("ND_geompropvalue_float"));
        rd.CreateInput(TfToken("geomprop"), SdfValueTypeNames->String).Set(std::string("density"));

        UsdShadeShader rg = UsdShadeShader::Define(stage, SdfPath("/VolMat/Glow"));
        rg.CreateIdAttr().Set(TfToken("ND_geompropvalue_color3"));
        rg.CreateInput(TfToken("geomprop"), SdfValueTypeNames->String).Set(std::string("glow"));

        UsdShadeShader scat = UsdShadeShader::Define(stage, SdfPath("/VolMat/Scat"));
        scat.CreateIdAttr().Set(TfToken("ND_multiply_vector3FA"));
        scat.CreateInput(TfToken("in1"), SdfValueTypeNames->Vector3f).Set(GfVec3f(0.7f, 0.5f, 0.4f));
        scat.CreateInput(TfToken("in2"), SdfValueTypeNames->Float)
            .ConnectToSource(rd.CreateOutput(TfToken("out"), SdfValueTypeNames->Float));

        UsdShadeShader absN = UsdShadeShader::Define(stage, SdfPath("/VolMat/Abs"));
        absN.CreateIdAttr().Set(TfToken("ND_multiply_vector3FA"));
        absN.CreateInput(TfToken("in1"), SdfValueTypeNames->Vector3f).Set(GfVec3f(0.2f, 0.35f, 0.5f));
        absN.CreateInput(TfToken("in2"), SdfValueTypeNames->Float)
            .ConnectToSource(rd.CreateOutput(TfToken("out"), SdfValueTypeNames->Float));

        UsdShadeShader vdf = UsdShadeShader::Define(stage, SdfPath("/VolMat/Vdf"));
        vdf.CreateIdAttr().Set(TfToken("ND_anisotropic_vdf"));
        vdf.CreateInput(TfToken("scattering"), SdfValueTypeNames->Vector3f)
            .ConnectToSource(scat.CreateOutput(TfToken("out"), SdfValueTypeNames->Vector3f));
        vdf.CreateInput(TfToken("absorption"), SdfValueTypeNames->Vector3f)
            .ConnectToSource(absN.CreateOutput(TfToken("out"), SdfValueTypeNames->Vector3f));
        vdf.CreateInput(TfToken("anisotropy"), SdfValueTypeNames->Float).Set(0.3f);

        UsdShadeShader edf = UsdShadeShader::Define(stage, SdfPath("/VolMat/Edf"));
        edf.CreateIdAttr().Set(TfToken("ND_uniform_edf"));
        edf.CreateInput(TfToken("color"), SdfValueTypeNames->Color3f)
            .ConnectToSource(rg.CreateOutput(TfToken("out"), SdfValueTypeNames->Color3f));

        UsdShadeShader vs = UsdShadeShader::Define(stage, SdfPath("/VolMat/Volume"));
        vs.CreateIdAttr().Set(TfToken("ND_volume"));
        vs.CreateInput(TfToken("vdf"), SdfValueTypeNames->Token)
            .ConnectToSource(vdf.CreateOutput(TfToken("out"), SdfValueTypeNames->Token));
        vs.CreateInput(TfToken("edf"), SdfValueTypeNames->Token)
            .ConnectToSource(edf.CreateOutput(TfToken("out"), SdfValueTypeNames->Token));

        mat.CreateVolumeOutput().ConnectToSource(vs.CreateOutput(TfToken("out"), SdfValueTypeNames->Token));
        UsdShadeMaterialBindingAPI::Apply(vol.GetPrim()).Bind(mat);
        return stage;
    };

    auto [metal, cpu] = renderPair(makeStage, GfVec3d(0, 0, 5), 48);
    checkStatParity("volume/color", metal["color"], cpu["color"], 0.025, 0.06);
}
#endif

// ================================================================================================
// 9. Chiang hair BSDF curves + trilinear mipmap parity (Metal vs CPU)
// ================================================================================================
void testChiangHairAndMipParity()
{
    // 9a. Chiang hair BSDF on curved hair strands with strong backlighting (TT glow) + key light.
    {
        auto makeStage = [] {
            UsdStageRefPtr stage = UsdStage::CreateInMemory();
            UsdLuxDomeLight dome = UsdLuxDomeLight::Define(stage, SdfPath("/Dome"));
            dome.CreateIntensityAttr().Set(0.25f);
            UsdLuxDistantLight back = UsdLuxDistantLight::Define(stage, SdfPath("/BackLight"));
            back.CreateIntensityAttr().Set(4.0f);
            back.CreateColorAttr().Set(GfVec3f(1.0f, 0.9f, 0.75f));
            // Points from -z toward +z (behind the strands, lighting through TT).
            UsdGeomXformCommonAPI(back).SetRotate(GfVec3f(15.0f, 180.0f, 0.0f));
            UsdLuxDistantLight key = UsdLuxDistantLight::Define(stage, SdfPath("/KeyLight"));
            key.CreateIntensityAttr().Set(2.0f);
            UsdGeomXformCommonAPI(key).SetRotate(GfVec3f(-25.0f, 35.0f, 0.0f));

            UsdGeomBasisCurves hair = UsdGeomBasisCurves::Define(stage, SdfPath("/Hair"));
            hair.CreateTypeAttr().Set(UsdGeomTokens->cubic);
            hair.CreateBasisAttr().Set(UsdGeomTokens->bezier);
            VtIntArray counts;
            VtVec3fArray pts;
            VtFloatArray widths;
            for (int i = -4; i <= 4; ++i)
            {
                const float x = float(i) * 0.22f;
                const float z = float((i & 1) ? 0.08f : -0.08f);
                counts.push_back(4);
                pts.push_back(GfVec3f(x, -1.5f, z));
                pts.push_back(GfVec3f(x + 0.12f, -0.5f, z + 0.1f));
                pts.push_back(GfVec3f(x - 0.12f, 0.5f, z - 0.1f));
                pts.push_back(GfVec3f(x, 1.5f, z));
                for (int k = 0; k < 4; ++k)
                    widths.push_back(0.16f);
            }
            hair.CreateCurveVertexCountsAttr().Set(counts);
            hair.CreatePointsAttr().Set(pts);
            hair.CreateWidthsAttr().Set(widths);

            UsdShadeMaterial mat = UsdShadeMaterial::Define(stage, SdfPath("/HairMat"));
            UsdShadeShader mel = UsdShadeShader::Define(stage, SdfPath("/HairMat/Melanin"));
            mel.CreateIdAttr().Set(TfToken("ND_deon_hair_absorption_from_melanin"));
            mel.CreateInput(TfToken("melanin_concentration"), SdfValueTypeNames->Float).Set(0.45f);
            mel.CreateInput(TfToken("melanin_redness"), SdfValueTypeNames->Float).Set(0.55f);

            UsdShadeShader rough = UsdShadeShader::Define(stage, SdfPath("/HairMat/Rough"));
            rough.CreateIdAttr().Set(TfToken("ND_chiang_hair_roughness"));
            rough.CreateInput(TfToken("longitudinal"), SdfValueTypeNames->Float).Set(0.28f);
            rough.CreateInput(TfToken("azimuthal"), SdfValueTypeNames->Float).Set(0.35f);

            UsdShadeShader bsdf = UsdShadeShader::Define(stage, SdfPath("/HairMat/Chiang"));
            bsdf.CreateIdAttr().Set(TfToken("ND_chiang_hair_bsdf"));
            bsdf.CreateInput(TfToken("ior"), SdfValueTypeNames->Float).Set(1.55f);
            bsdf.CreateInput(TfToken("cuticle_angle"), SdfValueTypeNames->Float).Set(0.515f);
            bsdf.CreateInput(TfToken("absorption_coefficient"), SdfValueTypeNames->Vector3f)
                .ConnectToSource(mel.CreateOutput(TfToken("out"), SdfValueTypeNames->Vector3f));
            bsdf.CreateInput(TfToken("roughness_R"), SdfValueTypeNames->Float2)
                .ConnectToSource(rough.CreateOutput(TfToken("roughness_R"), SdfValueTypeNames->Float2));
            bsdf.CreateInput(TfToken("roughness_TT"), SdfValueTypeNames->Float2)
                .ConnectToSource(rough.CreateOutput(TfToken("roughness_TT"), SdfValueTypeNames->Float2));
            bsdf.CreateInput(TfToken("roughness_TRT"), SdfValueTypeNames->Float2)
                .ConnectToSource(rough.CreateOutput(TfToken("roughness_TRT"), SdfValueTypeNames->Float2));

            UsdShadeShader surf = UsdShadeShader::Define(stage, SdfPath("/HairMat/Surface"));
            surf.CreateIdAttr().Set(TfToken("ND_surface"));
            surf.CreateInput(TfToken("bsdf"), SdfValueTypeNames->Token)
                .ConnectToSource(bsdf.CreateOutput(TfToken("out"), SdfValueTypeNames->Token));
            mat.CreateSurfaceOutput().ConnectToSource(surf.CreateOutput(TfToken("out"), SdfValueTypeNames->Token));
            UsdShadeMaterialBindingAPI::Apply(hair.GetPrim()).Bind(mat);
            return stage;
        };
        auto [metal, cpu] = renderPair(makeStage, GfVec3d(0, 0, 4), 48);
        checkStatParity("chiang_hair/color", metal["color"], cpu["color"], 0.025, 0.06);
    }

    // 9b. Mipmapped tilted plane parity (Metal hardware trilinear vs CPU software trilinear).
    {
        const std::string png = tempPath("mip_tilted.png");
        {
            std::vector<uint8_t> data(16 * 16 * 4);
            for (int y = 0; y < 16; ++y)
                for (int x = 0; x < 16; ++x)
                {
                    const bool odd = ((x + y) & 1) != 0;
                    const size_t i = size_t(y * 16 + x) * 4;
                    data[i + 0] = odd ? 240 : 20;
                    data[i + 1] = odd ? 180 : 60;
                    data[i + 2] = odd ? 40 : 220;
                    data[i + 3] = 255;
                }
            HioImage::StorageSpec spec;
            spec.width = 16;
            spec.height = 16;
            spec.format = HioFormatUNorm8Vec4;
            spec.data = data.data();
            HioImageSharedPtr img = HioImage::OpenForWriting(png);
            check(img && img->Write(spec), "wrote mipmap parity png");
        }
        auto makeStage = [&] {
            UsdStageRefPtr stage = UsdStage::CreateInMemory();
            UsdGeomMesh floor = UsdGeomMesh::Define(stage, SdfPath("/Floor"));
            floor.CreatePointsAttr().Set(VtVec3fArray{{-6, -1.2f, 2}, {6, -1.2f, 2}, {6, -1.2f, -14}, {-6, -1.2f, -14}});
            floor.CreateFaceVertexCountsAttr().Set(VtIntArray{4});
            floor.CreateFaceVertexIndicesAttr().Set(VtIntArray{0, 1, 2, 3});
            floor.CreateSubdivisionSchemeAttr().Set(UsdGeomTokens->none);
            UsdGeomPrimvarsAPI(floor)
                .CreatePrimvar(TfToken("st"), SdfValueTypeNames->TexCoord2fArray, UsdGeomTokens->vertex)
                .Set(VtVec2fArray{{0, 0}, {1, 0}, {1, 1}, {0, 1}});

            UsdShadeMaterial mat = UsdShadeMaterial::Define(stage, SdfPath("/Mat"));
            UsdShadeShader surf = UsdShadeShader::Define(stage, SdfPath("/Mat/Surf"));
            surf.CreateIdAttr().Set(TfToken("ND_open_pbr_surface_surfaceshader"));
            surf.CreateInput(TfToken("base_weight"), SdfValueTypeNames->Float).Set(0.0f);
            surf.CreateInput(TfToken("specular_weight"), SdfValueTypeNames->Float).Set(0.0f);
            surf.CreateInput(TfToken("emission_luminance"), SdfValueTypeNames->Float).Set(1.0f);

            UsdShadeShader tile = UsdShadeShader::Define(stage, SdfPath("/Mat/Tile"));
            tile.CreateIdAttr().Set(TfToken("ND_tiledimage_color3"));
            UsdShadeInput fIn = tile.CreateInput(TfToken("file"), SdfValueTypeNames->Asset);
            fIn.Set(SdfAssetPath(png));
            fIn.GetAttr().SetColorSpace(TfToken("srgb_texture"));
            tile.CreateInput(TfToken("uvtiling"), SdfValueTypeNames->Float2).Set(GfVec2f(16.0f, 16.0f));
            surf.CreateInput(TfToken("emission_color"), SdfValueTypeNames->Color3f)
                .ConnectToSource(tile.CreateOutput(TfToken("out"), SdfValueTypeNames->Color3f));
            mat.CreateSurfaceOutput().ConnectToSource(surf.CreateOutput(TfToken("out"), SdfValueTypeNames->Token));
            UsdShadeMaterialBindingAPI::Apply(floor.GetPrim()).Bind(mat);
            return stage;
        };
        auto [metal, cpu] = renderPair(makeStage, GfVec3d(0, 1.0, 5), 4);
        const Stats s = compareColor(metal["color"], cpu["color"]);
        char text[180];
        std::snprintf(text, sizeof(text), "mipmap_tilted/color: relMean=%.3f%% apart=%.3f%% tileRelRms=%.3f%%",
                      s.relMean * 100.0, s.apart * 100.0, s.tileRelRms * 100.0);
        check(s.relMean < 0.005 && s.apart < 0.01 && s.tileRelRms < 0.01, text);
    }
}

}  // namespace

int main(int argc, char** argv)
{
    const std::string scenes = argc > 1 ? argv[1] : "tests/scenes";
    testSceneParity(scenes);
    testAllAovsParity(scenes);
    testCurvesAndPointsParity();
    testMotionBlurParity();
    testDofParity();
    testTextureAndAcesParity();
    testFireflyAndAdaptiveParity(scenes);
#ifdef UCR_HAS_OPENVDB
    testVolumeParity();
#endif
    testChiangHairAndMipParity();
    cleanupTempFiles();
    return failures == 0 ? 0 : 1;
}

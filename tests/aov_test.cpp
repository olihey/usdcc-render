// The AOVs of docs/ARCHITECTURE.md §9 through UsdImagingGL:
//  - the image is the same with and without them;
//  - light path expressions that share out all paths add up to it, light groups too;
//  - the guides fit the geometry, and Cryptomatte's ids and coverage the objects.
#include "core/aov.h"

#include "engine.h"
#include <pxr/base/gf/half.h>
#include <pxr/base/gf/range2f.h>
#include <pxr/base/gf/rect2i.h>
#include <pxr/base/gf/vec4d.h>
#include <pxr/base/tf/stringUtils.h>
#include <pxr/base/tf/token.h>
#include <pxr/imaging/cameraUtil/framing.h>
#include <pxr/imaging/hd/renderBuffer.h>
#include <pxr/imaging/hd/tokens.h>
#include <pxr/usd/kind/registry.h>
#include <pxr/usd/sdf/types.h>
#include <pxr/usd/usd/attribute.h>
#include <pxr/usd/usd/modelAPI.h>
#include <pxr/usd/usd/prim.h>
#include <pxr/usd/usd/primRange.h>
#include <pxr/usd/usd/stage.h>
#include <pxr/usdImaging/usdImagingGL/engine.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <vector>

PXR_NAMESPACE_USING_DIRECTIVE

namespace {

int failures = 0;

void check(bool ok, const std::string& what)
{
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok)
        ++failures;
}

struct Image
{
    size_t components = 0;
    std::vector<float> data;
    const float* at(size_t pixel) const { return &data[pixel * components]; }
    size_t pixels() const { return components ? data.size() / components : 0; }
};

struct Frame
{
    std::map<std::string, Image> aovs;
    VtDictionary stats;
    const Image& operator[](const std::string& name) const
    {
        static const Image none;
        const auto found = aovs.find(name);
        return found == aovs.end() ? none : found->second;
    }
};

// region, where it is not empty, renders that part of the image alone (rows from the top).
Frame render(const UsdStageRefPtr& stage, const std::vector<std::string>& aovs, int samples,
             const std::map<std::string, VtValue>& settings = {}, const GfRect2i& region = GfRect2i())
{
    UsdImagingGLEngine engine{ucrEngineParameters()};
    if (!engine.SetRendererPlugin(TfToken("HdUcrRendererPlugin")))
        check(false, "renderer loads");
    engine.SetEnablePresentation(false);
    engine.SetRendererSetting(TfToken("ucr:maxSamples"), VtValue(samples));
    engine.SetRendererSetting(TfToken("ucr:noiseThreshold"), VtValue(0.0f));
    engine.SetRendererSetting(TfToken("ucr:interactiveDenoise"), VtValue(false));
    for (const auto& [name, value] : settings)
        engine.SetRendererSetting(TfToken(name), value);
    engine.SetCameraPath(SdfPath("/World/Camera"));
    if (region.IsEmpty())
        engine.SetRenderViewport(GfVec4d(0, 0, 320, 240));
    else
    {
        engine.SetRenderBufferSize(GfVec2i(320, 240));
        engine.SetFraming(CameraUtilFraming(GfRange2f(GfVec2f(0.0f), GfVec2f(320.0f, 240.0f)), region));
    }
    TfTokenVector names;
    for (const std::string& name : aovs)
        names.emplace_back(name);
    engine.SetRendererAovs(names);
    for (int i = 0; i < 100000 && (i == 0 || !engine.IsConverged()); ++i)
        engine.Render(stage->GetPseudoRoot(), UsdImagingGLRenderParams());
    Frame frame;
    frame.stats = engine.GetRenderStats();
    for (const TfToken& name : names)
    {
        HdRenderBuffer* buffer = engine.GetAovRenderBuffer(name);
        if (!buffer)
        {
            check(false, "has a buffer: " + name.GetString());
            continue;
        }
        buffer->Resolve();
        const void* data = buffer->Map();
        Image image;
        image.components = HdGetComponentCount(buffer->GetFormat());
        image.data.resize(size_t(buffer->GetWidth()) * buffer->GetHeight() * image.components);
        const HdFormat type = HdGetComponentFormat(buffer->GetFormat());
        for (size_t i = 0; i < image.data.size(); ++i)
            image.data[i] = type == HdFormatFloat16  ? float(static_cast<const GfHalf*>(data)[i])
                            : type == HdFormatInt32 ? float(static_cast<const int32_t*>(data)[i])
                                                    : static_cast<const float*>(data)[i];
        buffer->Unmap();
        frame.aovs[name.GetString()] = std::move(image);
    }
    return frame;
}

// The sum of the named passes' colours against an image, relative to each pixel's brightness.
void checkSum(const Frame& frame, const std::vector<std::string>& passes, const std::string& total, const std::string& what)
{
    const Image& whole = frame[total];
    double most = 0.0, lit = 0.0;
    for (size_t p = 0; p < whole.pixels(); ++p)
        for (size_t c = 0; c < 3; ++c)
        {
            double sum = 0.0;
            for (const std::string& pass : passes)
                if (frame[pass].pixels() == whole.pixels())
                    sum += frame[pass].at(p)[c];
            lit += sum;
            most = std::max(most, std::abs(sum - whole.at(p)[c]) / (0.05 + whole.at(p)[c]));
        }
    check(whole.pixels() > 0 && lit > 0.0 && most < 2e-3,
          TfStringPrintf("%s (largest relative difference %.2g)", what.c_str(), most));
}

double mean(const Image& image)
{
    double sum = 0.0;
    for (size_t p = 0; p < image.pixels(); ++p)
        sum += image.at(p)[0] + image.at(p)[1] + image.at(p)[2];
    return image.pixels() ? sum / double(image.pixels() * 3) : 0.0;
}

// The images of one set of expressions that share out every path, on one scene.
// Guided paths learn from each other on many threads, so no two images of them are the same.
void checkPasses(const UsdStageRefPtr& stage, const std::string& scene,
                 const std::map<std::string, VtValue>& settings = {}, bool repeatable = true)
{
    const std::vector<std::string> first = {"lpe:C[LO]",        "lpe:C<RD>.*[LO]",      "lpe:C<RG>.*[LO]",
                                            "lpe:C<RS>.*[LO]",  "lpe:C<T.>.*[LO]",      "lpe:CV.*[LO]"};
    std::vector<std::string> aovs = {"color", "lpe:C.*[LO]", "lpe:C[LO]", "lpe:C.[LO]", "lpe:C.+D[LO]", "lpe:C.+[^D][LO]"};
    for (const std::string& name : first)
        if (std::find(aovs.begin(), aovs.end(), name) == aovs.end())
            aovs.push_back(name);
    const Frame plain = render(stage, {"color"}, 64, settings), frame = render(stage, aovs, 64, settings);
    // Another kernel variant, so the compiler may round differently, and at an edge a rare
    // path goes the other way.
    const Image &without = plain["color"], &with = frame["color"];
    double apart = 0.0;
    size_t differ = 0;
    for (size_t i = 0; i < without.data.size() && without.data.size() == with.data.size(); ++i)
    {
        const double d = std::abs(double(without.data[i]) - with.data[i]) / (0.05 + std::abs(without.data[i]));
        apart = std::max(apart, d);
        differ += d > 1e-3;
    }
    check(!without.data.empty() && without.data.size() == with.data.size() &&
              (repeatable ? differ < 10 : std::abs(mean(without) - mean(with)) < 5e-3 * mean(without)),
          TfStringPrintf("%s: the image is the same with AOVs as without (%zu values differ, at most %.2g)",
                         scene.c_str(), differ, apart));
    checkSum(frame, {"lpe:C.*[LO]"}, "color", scene + ": all paths are the image");
    checkSum(frame, first, "color", scene + ": passes by first event add up to it");
    // The last event of a path of two or more: here a branch has to be picked, so the passes
    // are noisy, but their sum is right on average.
    const double total = mean(frame["color"]);
    const double sum = mean(frame["lpe:C[LO]"]) + mean(frame["lpe:C.[LO]"]) + mean(frame["lpe:C.+D[LO]"]) +
                       mean(frame["lpe:C.+[^D][LO]"]);
    check(std::abs(sum - total) < 2e-3 * total,
          TfStringPrintf("%s: passes by last event add up on average (%.6f of %.6f)", scene.c_str(), sum, total));
    bool alpha = true;
    for (size_t p = 0; p < frame["color"].pixels(); ++p)
        alpha = alpha && std::abs(frame["lpe:C<RD>.*[LO]"].at(p)[3] - frame["color"].at(p)[3]) < 2e-3f;
    check(alpha, scene + ": passes have the image's alpha");
}

// UsdLux's diffuse and specular multipliers on every light: with one bounce each pass scales by its
// own, whether the light was sampled or a BSDF ray found it, and the passes still make up the image.
void checkMultipliers(const std::string& file, const std::string& scene)
{
    const UsdStageRefPtr stage = UsdStage::Open(file);
    if (!stage)
        return check(false, scene + " opens");
    stage->SetEditTarget(stage->GetSessionLayer());
    const std::string diffuse = "lpe:C<.D>L", rest = "lpe:C<.[GS]>L";
    const std::vector<std::string> names = {"color", diffuse, rest, "lpe:CL", "lpe:C.*O"};
    const std::map<std::string, VtValue> settings = {{"ucr:maxBounces", VtValue(1)}};
    const Frame before = render(stage, names, 64, settings);
    int lights = 0;
    for (const UsdPrim& prim : stage->Traverse())
        if (TfStringEndsWith(prim.GetTypeName().GetString(), "Light"))
        {
            prim.CreateAttribute(TfToken("inputs:diffuse"), SdfValueTypeNames->Float).Set(0.25f);
            prim.CreateAttribute(TfToken("inputs:specular"), SdfValueTypeNames->Float).Set(2.0f);
            ++lights;
        }
    const Frame after = render(stage, names, 64, settings);
    size_t differ = 0;
    double lit[2] = {};
    for (size_t p = 0; p < before["color"].pixels() && p < after["color"].pixels(); ++p)
        for (size_t c = 0; c < 3; ++c)
        {
            const double d = 0.25 * before[diffuse].at(p)[c], s = 2.0 * before[rest].at(p)[c];
            lit[0] += d;
            lit[1] += s;
            differ += std::abs(after[diffuse].at(p)[c] - d) > 2e-3 * (0.05 + d) ||
                      std::abs(after[rest].at(p)[c] - s) > 2e-3 * (0.05 + s);
        }
    check(lights > 0 && lit[0] > 0.0 && lit[1] > 0.0 && differ < 10,
          TfStringPrintf("%s: diffuse and specular scale their passes (%zu values differ)", scene.c_str(), differ));
    checkSum(after, {diffuse, rest, "lpe:CL", "lpe:C.*O"}, "color", scene + ": scaled passes add up to the image");
}

}  // namespace

int main(int argc, char** argv)
{
    if (argc < 2)
        return 2;
    const std::string scenes = argv[1];
    UsdStageRefPtr features = UsdStage::Open(scenes + "/m1_features.usda");
    UsdStageRefPtr lights = UsdStage::Open(scenes + "/m3_lights.usda");
    UsdStageRefPtr materials = UsdStage::Open(scenes + "/m2_materials.usda");
    if (!features || !lights || !materials)
        return 2;
    checkPasses(features, "features");
    checkPasses(materials, "materials");
    checkPasses(lights, "lights", {{"ucr:clampIndirect", VtValue(1.0f)}});
    checkMultipliers(scenes + "/m3_lights.usda", "lights");
    checkMultipliers(scenes + "/m1_features.usda", "features");
    checkPasses(features, "guided features", {{"ucr:pathGuiding", VtValue(true)}}, false);

    // Light groups, in both spellings.
    lights->SetEditTarget(lights->GetSessionLayer());
    const auto setGroup = [&](const char* prim, const char* attribute, const char* group) {
        lights->GetPrimAtPath(SdfPath(std::string("/World/Lights/") + prim))
            .CreateAttribute(TfToken(attribute), SdfValueTypeNames->String).Set(std::string(group));
    };
    setGroup("Rect", "inputs:ucr:lightGroup", "warm");
    setGroup("Sphere", "inputs:ri:light:lightGroup", "warm");
    setGroup("Disk", "inputs:ucr:lightGroup", "cold");
    {
        const Frame frame = render(lights, {"color", "lpe:C.*L", "lpe:C.*<L.'warm'>", "lpe:C.*<L.'cold'>", "lpe:C.*O"}, 64);
        double warm[3] = {}, cold[3] = {};
        bool within = true;
        for (size_t p = 0; p < frame["color"].pixels(); ++p)
            for (size_t c = 0; c < 3; ++c)
            {
                const double w = frame["lpe:C.*<L.'warm'>"].at(p)[c], k = frame["lpe:C.*<L.'cold'>"].at(p)[c];
                warm[c] += w;
                cold[c] += k;
                within = within && w + k <= frame["lpe:C.*L"].at(p)[c] * 1.001 + 1e-4;
            }
        check(warm[0] > warm[2] * 1.5 && cold[2] > cold[0] * 1.5 && within, "light groups hold their lights");
        checkSum(frame, {"lpe:C.*L", "lpe:C.*O"}, "color", "lights and glowing geometry add up");
    }

    // Guides and Cryptomatte.
    std::vector<std::string> aovs = {"color", "depth", "normal", "Neye", "Peye", "cameraDepth", "albedo",
                                     "diffuseAlbedo", "specularAlbedo", "roughness", "sampleCount",
                                     "primvars:displayColor"};
    for (const char* layer : {"cryptoObject", "cryptoMaterial", "cryptoAsset"})
        for (uint32_t level = 0; level < ucr::kCryptoLevels; ++level)
            aovs.push_back(TfStringPrintf("%s%02u", layer, level));
    features->SetEditTarget(features->GetSessionLayer());
    UsdModelAPI model(features->GetPrimAtPath(SdfPath("/World/Pillar2")));
    model.SetKind(KindTokens->component);
    model.SetAssetName("pillar");
    // Without the dome behind the scene, where the alpha is the dome's.
    const Frame frame = render(features, aovs, 64, {{"domeLightCameraVisibility", VtValue(false)}});
    const size_t width = 320, centre = 120 * width + 160;
    size_t wrongNormal = 0, wrongDepth = 0, wrongCoverage = 0, unknown = 0, surfaces = 0;
    std::set<std::string> seen[3];
    std::map<uint32_t, std::string> names[3];
    const VtValue* metadata = TfMapLookupPtr(frame.stats, "aovMetadata");
    check(metadata && metadata->IsHolding<VtDictionary>() && metadata->UncheckedGet<VtDictionary>().size() == 12,
          "Cryptomatte's attributes are in the render stats");
    for (const char* name : {"/World/Gold", "/World/Looks/Gold", "/World/Pillar/Shaft", "/World/GreenDisplayColor"})
        names[0][ucr::cryptoHash(name)] = name;
    for (size_t p = 0; p < frame["color"].pixels(); ++p)
    {
        const float alpha = frame["color"].at(p)[3];
        const float* n = frame["normal"].at(p);
        const float length = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
        if (length > 1.001f)
            ++wrongNormal;
        if (frame["depth"].at(p)[0] < 1.0f)
        {
            ++surfaces;
            const float* eye = frame["Peye"].at(p);
            if (std::abs(eye[2] + frame["cameraDepth"].at(p)[0]) > 1e-3f || frame["cameraDepth"].at(p)[0] <= 0.0f)
                ++wrongDepth;
        }
        float coverage = 0.0f;
        for (int level = 0; level < 3; ++level)
        {
            const float* c = frame[TfStringPrintf("cryptoObject%02d", level)].at(p);
            coverage += c[1] + c[3];
            for (int i = 0; i < 4; i += 2)
            {
                uint32_t id;
                std::memcpy(&id, &c[i], sizeof(id));
                if (c[i + 1] > 0.0f && names[0].count(id))
                    seen[0].insert(names[0][id]);
                if (c[i + 1] > 0.0f && id == 0u)
                    ++unknown;
            }
        }
        if (std::abs(coverage - alpha) > 1e-2f)
            ++wrongCoverage;
    }
    check(surfaces > 10000 && wrongNormal == 0 && wrongDepth == 0, "normals and depths are right");
    check(wrongCoverage == 0 && unknown == 0,
          TfStringPrintf("Cryptomatte's coverage is the alpha (%zu pixels are not)", wrongCoverage));
    check(seen[0].count("/World/Gold") && seen[0].count("/World/GreenDisplayColor") && !seen[0].count("/World/Looks/Gold"),
          "objects have their stage paths");
    check(frame["sampleCount"].at(centre)[0] == 64.0f, "sample counts");
    std::string manifest;
    if (metadata)
        for (const auto& [name, value] : metadata->UncheckedGet<VtDictionary>())
            if (TfStringEndsWith(name, "/manifest"))
                manifest += value.UncheckedGet<std::string>() + "\n";
    std::printf("%s", manifest.c_str());
    for (const char* name : {"\"/World/Pillar/", "\"/World/Pillar2/", "\"/World/Looks/Gold\"", "\"/World/Pebbles/Prototypes/Small",
                             "\"pillar\""})
        check(manifest.find(name) != std::string::npos, std::string("the manifest has ") + name);

    // A tile is the whole image's pixels there, and nothing around them.
    {
        const std::vector<std::string> names = {"color", "cameraDepth", "cryptoObject00"};
        const GfRect2i tile(GfVec2i(40, 30), 120, 70);
        const Frame whole = render(features, names, 16), part = render(features, names, 16, {}, tile);
        size_t inside = 0, outside = 0, nothing = 0;
        for (const std::string& name : names)
            for (size_t p = 0; p < whole[name].pixels(); ++p)
            {
                const GfVec2i at(int(p % width), 239 - int(p / width));  // buffers start at the bottom
                const float *a = whole[name].at(p), *b = part[name].at(p);
                if (!tile.Contains(at))
                    outside += b[0] != 0.0f;
                else if (std::memcmp(a, b, whole[name].components * sizeof(float)) != 0 && std::abs(a[0] - b[0]) > 1e-3f * std::abs(a[0]))
                    ++inside;
                nothing += a[0] != 0.0f;
            }
        check(nothing > 10000 && inside < 40 && outside == 0,
              TfStringPrintf("a tile is the whole image's part (%zu values differ, %zu outside it)", inside, outside));
    }

    // Denoised, where there is a library for it: closer to the converged image, alpha kept.
    {
        const std::vector<std::string> names = {"color", "lpe:C.*L"};
        // The converged reference is rendered only when there is a denoiser to judge: 4096 samples on a
        // CPU of few threads (CI's) take longer than the test may.
        const Frame denoised = render(materials, names, 16, {{"ucr:denoise", VtValue(std::string("all"))}});
        const VtValue* ms = TfMapLookupPtr(denoised.stats, "denoiseMs");
        if (!ms || !ms->IsHolding<double>() || ms->UncheckedGet<double>() <= 0.0)
            std::printf("skip denoising: there is no Open Image Denoise here\n");
        else
        {
            const Frame noisy = render(materials, names, 16), clean = render(materials, names, 4096);
            for (const std::string& name : names)
            {
                double before = 0.0, after = 0.0, alpha = 0.0;
                for (size_t p = 0; p < clean[name].pixels(); ++p)
                {
                    alpha = std::max(alpha, std::abs(double(denoised[name].at(p)[3]) - noisy[name].at(p)[3]));
                    for (size_t c = 0; c < 3; ++c)
                    {
                        const double reference = clean[name].at(p)[c], scale = 1.0 / (reference + 0.1);
                        before += std::pow((noisy[name].at(p)[c] - reference) * scale, 2.0);
                        after += std::pow((denoised[name].at(p)[c] - reference) * scale, 2.0);
                    }
                }
                check(after < 0.25 * before && alpha == 0.0,
                      TfStringPrintf("%s denoised has %.1f%% of the squared error (%.0f ms)", name.c_str(),
                                     100.0 * after / before, ms->UncheckedGet<double>()));
            }
        }
    }

    std::printf(failures ? "%d checks failed\n" : "all passed\n", failures);
    return failures ? 1 : 0;
}

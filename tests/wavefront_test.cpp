// The wavefront driver (kernel/integrator/wavefront.h) against the megakernel: the same image within
// noise, the same depth and ids, sorted by material or not. Both drivers draw the same random numbers,
// so with the same seed they differ only where rounding sends a path another way; another seed of the
// megakernel is the measure of noise they are held to.
//
// wavefront_test --bench stage WxH samples [camera] times both drivers on a stage instead: ms per
// sample, each the best of three images after one to warm up. Without a camera the stage is framed
// from its bounds, from the front and above.
#include "viewport.h"

#include <pxr/base/gf/frustum.h>
#include <pxr/imaging/hd/tokens.h>
#include <pxr/usd/usdGeom/bboxCache.h>
#include <pxr/usd/usdGeom/metrics.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace {

constexpr int kSamples = 128;
constexpr int kTile = 8;

struct Render
{
    Image color, depth, primId;
    std::string driver;
};

// moving: at time 1 with the shutter open half a frame, so that what moves is blurred.
Render render(const std::string& path, const GfVec3d& eye, bool moving, bool wavefront, bool sort, int seed)
{
    UsdStageRefPtr stage = UsdStage::Open(path);
    Viewport viewport(stage, eye, kSamples);
    if (moving)
    {
        UsdGeomCamera camera(stage->GetPrimAtPath(SdfPath("/Camera")));
        camera.CreateShutterOpenAttr(VtValue(-0.25));
        camera.CreateShutterCloseAttr(VtValue(0.25));
    }
    // Colour, depth and ids alone: other AOVs are left to the megakernel.
    viewport.setAovs({HdAovTokens->color, HdAovTokens->depth, HdAovTokens->primId});
    viewport.set("ucr:wavefront", VtValue(wavefront));
    viewport.set("ucr:wavefrontSort", VtValue(sort));
    viewport.set("ucr:seed", VtValue(seed));
    auto images = viewport.at(0, moving ? UsdTimeCode(1.0) : UsdTimeCode::Default());
    Render r;
    r.color = images.at("color");
    r.depth = images.at("depth");
    r.primId = images.at("primId");
    const VtDictionary stats = viewport.stats();
    auto it = stats.find("driver");
    r.driver = it != stats.end() && it->second.IsHolding<std::string>() ? it->second.UncheckedGet<std::string>() : "";
    return r;
}

double mean(const Image& image)
{
    double sum = 0.0;
    for (size_t p = 0; p < image.size() / 4; ++p)
        sum += image[p * 4] + image[p * 4 + 1] + image[p * 4 + 2];
    return sum / double(image.size() / 4 * 3);
}

// RMS of the differences of 8x8 tile means, over the colour's three channels.
double tileRms(const Image& a, const Image& b)
{
    double sq = 0.0;
    int tiles = 0;
    for (int ty = 0; ty < kSize / kTile; ++ty)
        for (int tx = 0; tx < kSize / kTile; ++tx)
            for (int c = 0; c < 3; ++c)
            {
                double d = 0.0;
                for (int y = ty * kTile; y < (ty + 1) * kTile; ++y)
                    for (int x = tx * kTile; x < (tx + 1) * kTile; ++x)
                    {
                        const size_t i = size_t(y * kSize + x) * 4 + size_t(c);
                        d += double(a[i]) - double(b[i]);
                    }
                d /= double(kTile * kTile);
                sq += d * d;
                ++tiles;
            }
    return std::sqrt(sq / double(tiles));
}

// Share of pixels whose first channel differs.
double apart(const Image& a, const Image& b, double tolerance)
{
    size_t off = 0;
    for (size_t p = 0; p < a.size() / 4; ++p)
        off += std::abs(double(a[p * 4]) - double(b[p * 4])) > tolerance ? 1 : 0;
    return double(off) / double(a.size() / 4);
}

std::string format(const char* f, double a, double b = 0.0, double c = 0.0)
{
    char text[200];
    std::snprintf(text, sizeof(text), f, a, b, c);
    return text;
}

void compare(const std::string& scenes, const std::string& name, const GfVec3d& eye, bool moving = false)
{
    const std::string path = scenes + "/" + name;
    const Render mega = render(path, eye, moving, false, true, 0);
    const Render other = render(path, eye, moving, false, true, 1);  // the noise between two megakernel images
    const double noise = tileRms(mega.color, other.color);
    check(mega.driver == "megakernel", name + ": the megakernel renders by default");
    for (bool sort : {true, false})
    {
        const std::string what = name + (sort ? ", sorted by material" : ", unsorted");
        const Render wave = render(path, eye, moving, true, sort, 0);
        check(wave.driver == "wavefront", what + ": the wavefront driver renders it (" + wave.driver + ")");
        const double rms = tileRms(mega.color, wave.color);
        check(rms <= 0.75 * noise + 1e-4,
              what + format(": tiles %.5f apart, two seeds of the megakernel %.5f", rms, noise));
        const double m = mean(mega.color), w = mean(wave.color);
        check(std::abs(m - w) <= 0.01 * std::max(m, 1e-3), what + format(": mean %.5f, megakernel %.5f", w, m));
        // Same random numbers: pixels apart only where rounding sent a path another way.
        double most = 0.0;
        for (size_t i = 0; i < mega.color.size(); ++i)
            most = std::max(most, double(std::abs(mega.color[i] - wave.color[i])));
        const double off = apart(mega.color, wave.color, 1e-3);
        check(off < 0.02, what + format(": %.3f%% of pixels differ (%.2f%% between seeds), by %.2g at most", 100.0 * off,
                                        100.0 * apart(mega.color, other.color, 1e-3), most));
        check(apart(mega.depth, wave.depth, 1e-6) == 0.0, what + ": the same depth");
        check(apart(mega.primId, wave.primId, 0.5) == 0.0, what + ": the same ids");
        double alphaDiff = 0.0;
        for (size_t p = 0; p < mega.color.size() / 4; ++p)
            alphaDiff = std::max(alphaDiff, double(std::abs(mega.color[p * 4 + 3] - wave.color[p * 4 + 3])));
        check(alphaDiff < 1e-4, what + format(": the same alpha (%.6f apart at most)", alphaDiff));
    }
}

double stat(const VtDictionary& stats, const char* name)
{
    auto it = stats.find(name);
    if (it == stats.end())
        return 0.0;
    const VtValue& v = it->second;
    return v.IsHolding<double>() ? v.UncheckedGet<double>()
           : v.IsHolding<int>()  ? double(v.UncheckedGet<int>())
           : v.IsHolding<int64_t>() ? double(v.UncheckedGet<int64_t>())
                                    : 0.0;
}

int bench(const std::string& path, int width, int height, int samples, const std::string& cameraPath)
{
    UsdStageRefPtr stage = UsdStage::Open(path);
    if (!stage)
        return 2;
    GfFrustum frustum;
    if (const UsdGeomCamera camera{stage->GetPrimAtPath(SdfPath(cameraPath.empty() ? "/" : cameraPath))})
        frustum = camera.GetCamera(UsdTimeCode::Default()).GetFrustum();
    else
    {
        // From the front and a little above, the whole stage in view at 50 degrees.
        UsdGeomBBoxCache cache(UsdTimeCode::Default(), {UsdGeomTokens->default_, UsdGeomTokens->render});
        const GfRange3d box = cache.ComputeWorldBound(stage->GetPseudoRoot()).ComputeAlignedRange();
        const GfVec3d centre = box.GetMidpoint();
        const double radius = 0.5 * box.GetSize().GetLength();
        const bool zUp = UsdGeomGetStageUpAxis(stage) == UsdGeomTokens->z;
        const GfVec3d up = zUp ? GfVec3d(0, 0, 1) : GfVec3d(0, 1, 0);
        const GfVec3d back = zUp ? GfVec3d(0, -1, 0) : GfVec3d(0, 0, 1);
        const GfVec3d eye = centre + (back * 0.9 + up * 0.45).GetNormalized() * (radius / std::tan(GfDegreesToRadians(25.0)));
        frustum.SetPerspective(50.0, true, double(width) / double(height), radius * 0.01, radius * 10.0);
        frustum.SetPositionAndRotationFromMatrix(GfMatrix4d().SetLookAt(eye, centre, up).GetInverse());
        std::printf("framed: eye (%g, %g, %g), at (%g, %g, %g)\n", eye[0], eye[1], eye[2], centre[0], centre[1], centre[2]);
    }
    const double aspect = double(width) / double(height);
    const GfRange2d window = frustum.GetWindow();
    const double w = std::max(window.GetSize()[0], window.GetSize()[1] * aspect) * 0.5;
    frustum.SetWindow(GfRange2d(GfVec2d(-w, -w / aspect), GfVec2d(w, w / aspect)));

    UsdImagingGLEngine engine;
    if (!engine.SetRendererPlugin(TfToken("HdUcrRendererPlugin")))
        return 2;
    engine.SetEnablePresentation(false);
    engine.SetRenderViewport(GfVec4d(0, 0, width, height));
    engine.SetCameraState(frustum.ComputeViewMatrix(), frustum.ComputeProjectionMatrix());
    engine.SetRendererAovs({HdAovTokens->color});
    engine.SetRendererSetting(TfToken("ucr:noiseThreshold"), VtValue(0.0f));
    engine.SetRendererSetting(TfToken("ucr:viewportDenoise"), VtValue(false));
    engine.SetRendererSetting(TfToken("ucr:interactiveDenoise"), VtValue(false));
    engine.SetRendererSetting(TfToken("ucr:frameBudgetMs"), VtValue(1000));
    UsdImagingGLRenderParams params;
    int seed = 0;
    // An image with these settings, and its time a sample.
    auto image = [&](bool wavefront, bool sort, int count, std::string* driver) {
        engine.SetRendererSetting(TfToken("ucr:wavefront"), VtValue(wavefront));
        engine.SetRendererSetting(TfToken("ucr:wavefrontSort"), VtValue(sort));
        engine.SetRendererSetting(TfToken("ucr:maxSamples"), VtValue(count));
        engine.SetRendererSetting(TfToken("ucr:seed"), VtValue(++seed));  // starts it again
        for (int i = 0; i < 100000 && (i == 0 || !engine.IsConverged()); ++i)
            engine.Render(stage->GetPseudoRoot(), params);
        const VtDictionary stats = engine.GetRenderStats();
        if (driver)
        {
            auto it = stats.find("driver");
            *driver = it != stats.end() && it->second.IsHolding<std::string>() ? it->second.UncheckedGet<std::string>() : "";
        }
        return 1000.0 * stat(stats, "totalClockTime") / std::max(stat(stats, "samples"), 1.0);
    };
    // Every pipeline made before anything is timed.
    for (int i = 0; i < 600 && (i == 0 || stat(engine.GetRenderStats(), "backgroundWork") != 0.0); ++i)
        image(false, true, 4, nullptr);
    std::printf("%s  %dx%d  %d samples\n", path.c_str(), width, height, samples);
    struct Config
    {
        const char* name;
        bool wavefront, sort;
    };
    for (const Config c : {Config{"megakernel", false, true}, Config{"wavefront, sorted", true, true},
                           Config{"wavefront, unsorted", true, false}})
    {
        std::string driver;
        image(c.wavefront, c.sort, 4, &driver);
        double best = 1e30;
        for (int k = 0; k < 3; ++k)
            best = std::min(best, image(c.wavefront, c.sort, samples, nullptr));
        std::printf("  %-20s %7.2f ms per sample  (%s)\n", c.name, best, driver.c_str());
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv)
{
    if (argc >= 5 && std::string(argv[1]) == "--bench")
    {
        int width = 0, height = 0;
        if (std::sscanf(argv[3], "%dx%d", &width, &height) != 2)
            return 2;
        return bench(argv[2], width, height, std::atoi(argv[4]), argc > 5 ? argv[5] : "");
    }
    if (argc < 2)
    {
        std::fprintf(stderr, "usage: wavefront_test scenes\n       wavefront_test --bench stage WxH samples [camera]\n");
        return 2;
    }
    const std::string scenes = argv[1];
    compare(scenes, "m1_features.usda", GfVec3d(3, 2.5, 5));  // meshes, instancing, dome, sun, emitters
    compare(scenes, "m2_materials.usda", GfVec3d(0, 4, 12));  // OpenPBR lobes, transmission, cut-outs
    compare(scenes, "m3_lights.usda", GfVec3d(0, 4, 12));     // local lights, IES, light tree
    compare(scenes, "dispersion.usda", GfVec3d(0, 2.8, 9.2)); // glass with dispersion: wavelengths a path
    // A textured cut-out, a mirror and glass, and a sphere that moves while the shutter is open.
    compare(scenes, "denoise_hard.usda", GfVec3d(0, 2.4, 9), true);
    std::printf("%s\n", failures == 0 ? "all passed" : "FAILED");
    return failures == 0 ? 0 : 1;
}

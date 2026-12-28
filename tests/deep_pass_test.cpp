// The deep bounces in a dispatch of their own (ucr:deepPass, kernel/integrator/survivors.h): the
// image and its AOVs are those of one dispatch to the bit, whatever a path may carry, with adaptive
// sampling, and in an image that takes more than one band. Metal only. It runs with UCR_PROFILE=1,
// which waits for the scene's own pipelines and says how many paths the second dispatch had, and
// UCR_DEEP_PASS_MIN=0, or images this small would not have it.
//
// --bands: that image alone. --few: an image with few such paths goes back to one dispatch. --background: without waiting for them, a render starts in one dispatch and changes over.
#include "viewport.h"

#include <pxr/usd/usdGeom/xformCommonAPI.h>

#include <chrono>

namespace {

struct Frame
{
    std::map<std::string, Image> images;
    std::vector<double> deep;  // each sample's paths in the second dispatch, -1 where there was none
};

std::vector<double> deepPaths(const VtDictionary& stats)
{
    const VtDictionary bench = VtDictionaryGet<VtDictionary>(stats, "bench", VtDefault = VtDictionary());
    const VtDoubleArray paths = VtDictionaryGet<VtDoubleArray>(bench, "sampleDeepPaths", VtDefault = VtDoubleArray());
    return {paths.begin(), paths.end()};
}

using Setup = std::function<void(Viewport&, const UsdStageRefPtr&)>;

struct Case
{
    std::string name;
    std::string file;
    GfVec3d eye;
    int samples = 16;
    Setup setup = {};
    TfTokenVector aovs = {};
    bool splits = true;  // whether it may have the second dispatch at all
};

Frame render(const Case& c, const std::string& scenes, bool deepPass)
{
    UsdStageRefPtr stage = UsdStage::Open(scenes + "/" + c.file);
    stage->SetEditTarget(stage->GetSessionLayer());
    Viewport view(stage, c.eye, c.samples, c.aovs);
    view.set("ucr:backend", VtValue(std::string("metal")));
    view.set("ucr:deepPass", VtValue(deepPass));
    if (c.setup)
        c.setup(view, stage);
    Frame frame;
    frame.images = view.at(0, UsdTimeCode(1.0));
    frame.deep = deepPaths(view.stats());
    return frame;
}

void compare(const Case& c, const std::string& scenes)
{
    const Frame one = render(c, scenes, false), two = render(c, scenes, true);
    double most1 = -1.0, paths = 0.0, least = 1.0;
    for (const double n : one.deep)
        most1 = std::max(most1, n);
    for (const double n : two.deep)
    {
        paths += n;
        least = std::min(least, n);
    }
    check(!one.deep.empty() && most1 < 0.0, c.name + ": off, every sample is one dispatch");
    if (c.splits)
        check(!two.deep.empty() && least >= 0.0 && paths > 0.0,
              c.name + ": on, every sample has the second dispatch (" + std::to_string(int64_t(paths)) + " paths)");
    else
        check(!two.deep.empty() && *std::max_element(two.deep.begin(), two.deep.end()) < 0.0,
              c.name + ": every sample is one dispatch");
    // Adaptive sampling stops pixels, and only the tiles that are left are traced.
    if (c.name == "adaptive")
        check(two.deep.back() < 0.8 * two.deep.front(), c.name + ": fewer paths at the end");
    double light = 0.0;
    for (const float v : one.images.at("color"))
        light += v;
    check(light > 0.0, c.name + ": there is something to see");
    check(one.deep.size() == two.deep.size(), c.name + ": as many samples (" + std::to_string(one.deep.size()) + ")");
    for (const auto& [name, image] : one.images)
        check(most(image, two.images.at(name)) == 0.0, c.name + ", " + name + ": the same to the bit");
}

// More pixels than the list has places: two bands and a rest that is no multiple of a threadgroup.
std::vector<float> renderLarge(const std::string& file, bool deepPass, float noiseThreshold, std::vector<double>* deep,
                               bool aovs = false)
{
    constexpr int kWidth = 1500, kHeight = 1405;
    UsdStageRefPtr stage = UsdStage::Open(file);
    UsdImagingGLEngine engine{ucrEngineParameters()};
    check(engine.SetRendererPlugin(TfToken("HdUcrRendererPlugin")), "renderer loads");
    engine.SetEnablePresentation(false);
    engine.SetRendererSetting(TfToken("ucr:backend"), VtValue(std::string("metal")));
    engine.SetRendererSetting(TfToken("ucr:maxSamples"), VtValue(noiseThreshold > 0.0f ? 64 : 4));
    engine.SetRendererSetting(TfToken("ucr:noiseThreshold"), VtValue(noiseThreshold));
    engine.SetRendererSetting(TfToken("ucr:minSamples"), VtValue(8));
    engine.SetRendererSetting(TfToken("ucr:interactiveDenoise"), VtValue(false));
    engine.SetRendererSetting(TfToken("ucr:deepPass"), VtValue(deepPass));
    engine.SetCameraPath(SdfPath("/World/Camera"));
    engine.SetRenderViewport(GfVec4d(0, 0, kWidth, kHeight));
    engine.SetRendererAovs(aovs ? TfTokenVector{HdAovTokens->color, HdAovTokens->depth, HdAovTokens->normal}
                                : TfTokenVector{HdAovTokens->color});
    UsdImagingGLRenderParams params;
    for (int i = 0; i < 100000 && (i == 0 || !engine.IsConverged()); ++i)
        engine.Render(stage->GetPseudoRoot(), params);
    *deep = deepPaths(engine.GetRenderStats());
    HdRenderBuffer* buffer = engine.GetAovRenderBuffer(HdAovTokens->color);
    std::vector<float> image;
    if (!buffer)
        return image;
    buffer->Resolve();
    const size_t values = size_t(kWidth) * kHeight * HdGetComponentCount(buffer->GetFormat());
    const void* data = buffer->Map();
    image.resize(values);
    for (size_t i = 0; i < values; ++i)
        image[i] = HdGetComponentFormat(buffer->GetFormat()) == HdFormatFloat16 ? float(static_cast<const GfHalf*>(data)[i])
                                                                               : static_cast<const float*>(data)[i];
    buffer->Unmap();
    return image;
}

void testBands(const std::string& scenes)
{
    for (const float threshold : {0.0f, 0.3f})
    {
        const std::string name = threshold > 0.0f ? "bands, adaptive" : "bands";
        std::vector<double> off, on;
        const std::vector<float> one = renderLarge(scenes + "/guiding_room.usda", false, threshold, &off);
        const std::vector<float> two = renderLarge(scenes + "/guiding_room.usda", true, threshold, &on);
        const double paths = on.empty() ? -1.0 : on[0];
        // More than a tenth of the pixels only when every band was traced.
        check(paths > 0.1 * 1500 * 1405, name + ": the second dispatches had " + std::to_string(int64_t(paths)) + " paths");
        if (threshold > 0.0f)
            check(!on.empty() && on.back() < 0.8 * on.front(), name + ": fewer paths at the end");
        check(!off.empty() && off[0] < 0.0 && off.size() == on.size(),
              name + ": as many samples (" + std::to_string(off.size()) + ")");
        check(!one.empty() && one == two, name + ": the same to the bit");
    }
    // And with AOVs, which is as many threadgroups as it takes to see one of them lose its alpha in
    // the first sample: a kernel without the lens did, about once in ten thousand of them
    // (MetalDevice::uses, device/metal/metal_device.mm).
    for (int i = 0; i < 2; ++i)
    {
        std::vector<double> off, on;
        const std::vector<float> one = renderLarge(scenes + "/guiding_room.usda", false, 0.0f, &off, true);
        const std::vector<float> two = renderLarge(scenes + "/guiding_room.usda", true, 0.0f, &on, true);
        size_t differ = 0;
        for (size_t v = 0; v < one.size() && v < two.size(); ++v)
            differ += one[v] != two[v];
        check(!one.empty() && one.size() == two.size() && differ == 0,
              "bands, with AOVs: the same to the bit (" + std::to_string(differ) + " values differ)");
    }
}

void testFew(const std::string& scenes)
{
    const Case c{"few paths", "m1_features.usda", GfVec3d(3, 2.5, 5), 16};
    const Frame frame = render(c, scenes, true);
    check(frame.deep.size() == 16 && frame.deep[0] > 0.0, "the first sample has the second dispatch");
    check(std::all_of(frame.deep.begin() + 1, frame.deep.end(), [](double n) { return n < 0.0; }),
          "it had few paths, and the others are one dispatch");
    check(most(frame.images, render(c, scenes, false).images) == 0.0, "the image is the same to the bit");
}

void testBackground(const std::string& scenes)
{
    UsdStageRefPtr stage = UsdStage::Open(scenes + "/guiding_room.usda");
    stage->SetEditTarget(stage->GetSessionLayer());
    // Enough samples for the pipelines to be compiled while it renders.
    const auto start = std::chrono::steady_clock::now();
    bool changed = false;
    Case c{"background", "guiding_room.usda", GfVec3d(-3.6, 1.7, 3.6), 512};
    for (int attempt = 0; attempt < 30 && !changed; ++attempt)
    {
        const Frame frame = render(c, scenes, true);
        const auto first = std::find_if(frame.deep.begin(), frame.deep.end(), [](double n) { return n >= 0.0; });
        changed = first != frame.deep.end();
        if (changed)
        {
            check(first != frame.deep.begin(), "the first sample did not wait: it was one dispatch");
            check(std::all_of(first, frame.deep.end(), [](double n) { return n >= 0.0; }),
                  "from sample " + std::to_string(first - frame.deep.begin()) + " on every one has the second dispatch");
            checkSame(frame.images, render(c, scenes, false).images, "the image is that of one dispatch");
        }
        else
            c.samples *= 2;
    }
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    check(changed, "the render changed over to two dispatches (" + std::to_string(seconds) + " s)");
}

}  // namespace

int main(int argc, char** argv)
{
    std::string scenes = "tests/scenes";
    bool background = false, bands = false, few = false;
    for (int i = 1; i < argc; ++i)
        if (std::string(argv[i]) == "--background")
            background = true;
        else if (std::string(argv[i]) == "--bands")
            bands = true;
        else if (std::string(argv[i]) == "--few")
            few = true;
        else
            scenes = argv[i];
    if (background || bands || few)
    {
        background ? testBackground(scenes) : bands ? testBands(scenes) : testFew(scenes);
        return failures == 0 ? 0 : 1;
    }

    const GfVec3d near(3, 2.5, 5), far(0, 4, 12), inside(-3.6, 1.7, 3.6);
    const auto set = [](const char* name, VtValue value) {
        return [name, value](Viewport& v, const UsdStageRefPtr&) { v.set(name, value); };
    };
    const Case cases[] = {
        {"features", "m1_features.usda", near},
        {"materials", "m2_materials.usda", far},
        {"lights", "m3_lights.usda", far},
        {"dispersion", "dispersion.usda", near},
        {"room", "guiding_room.usda", inside},
        // What a denoised viewport asks for: the guides follow mirrors and clear glass.
        {"denoiser's channels", "m2_materials.usda", far, 16, {},
         {TfToken("denoiseAlbedo"), TfToken("denoiseNormal"), TfToken("albedo"), TfToken("cryptoObject00")}},
        {"light paths", "m3_lights.usda", far, 8, {}, {TfToken("lpe:C<RD>.*[LO]")}, false},
        {"adaptive", "m1_features.usda", near, 128,
         [](Viewport& v, const UsdStageRefPtr&) {
             v.set("ucr:noiseThreshold", VtValue(0.2f));
             v.set("ucr:minSamples", VtValue(8));
         }},
        {"firefly re-weighting", "m3_lights.usda", far, 16, set("ucr:fireflyReweight", VtValue(true))},
        {"lens", "m1_features.usda", near, 16,
         [](Viewport&, const UsdStageRefPtr& stage) {
             UsdGeomCamera camera(stage->GetPrimAtPath(SdfPath("/Camera")));
             camera.GetFStopAttr().Set(0.05f);
             camera.GetFocusDistanceAttr().Set(5.0f);
         }},
        {"motion", "m1_features.usda", near, 16,
         [](Viewport&, const UsdStageRefPtr& stage) {
             UsdGeomCamera camera(stage->GetPrimAtPath(SdfPath("/Camera")));
             camera.GetShutterOpenAttr().Set(-0.5);
             camera.GetShutterCloseAttr().Set(0.5);
             UsdGeomSphere ball = UsdGeomSphere::Define(stage, SdfPath("/World/Moving"));
             UsdGeomXformCommonAPI moves(ball);
             moves.SetTranslate(GfVec3d(-1, 1, 1), UsdTimeCode(0.0));
             moves.SetTranslate(GfVec3d(1, 1.5, 1), UsdTimeCode(2.0));
         }},
        {"three bounces", "guiding_room.usda", inside, 8, set("ucr:maxBounces", VtValue(3)), {}, false},
        {"path guiding", "guiding_room.usda", inside, 8, set("ucr:pathGuiding", VtValue(true)), {}, false},
    };
    for (const Case& c : cases)
    {
        // Path guiding's sums arrive in another order each time, so only that it is one dispatch.
        if (c.name == "path guiding")
        {
            const Frame frame = render(c, scenes, true);
            check(!frame.deep.empty() && *std::max_element(frame.deep.begin(), frame.deep.end()) < 0.0,
                  c.name + ": every sample is one dispatch");
        }
        else
            compare(c, scenes);
    }
    return failures == 0 ? 0 : 1;
}

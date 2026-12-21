// Renders a scene through UsdImagingGL with usdcc Render and checks the render stats an
// application reads for progress (HdUcrRenderDelegate::GetRenderStats), with adaptive sampling
// off and on.
#include "engine.h"

#include <pxr/base/gf/vec4d.h>
#include <pxr/base/tf/token.h>
#include <pxr/base/vt/dictionary.h>
#include <pxr/usd/usd/prim.h>
#include <pxr/usd/usd/stage.h>
#include <pxr/usdImaging/usdImagingGL/engine.h>

#include <chrono>
#include <cstdio>
#include <string>

PXR_NAMESPACE_USING_DIRECTIVE

namespace {

int failures = 0;

void check(bool ok, const std::string& what)
{
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok)
        ++failures;
}

template <class T>
T stat(const VtDictionary& stats, const char* key, T fallback)
{
    auto it = stats.find(key);
    if (it == stats.end())
        return fallback;
    VtValue value = VtValue::Cast<T>(it->second);
    return value.IsHolding<T>() ? value.UncheckedGet<T>() : fallback;
}

// Renders until converged; checks the stats on the way and returns the last ones.
VtDictionary renderToEnd(UsdStageRefPtr const& stage, int maxSamples, float threshold, const std::string& name)
{
    UsdImagingGLEngine engine{ucrEngineParameters()};
    check(engine.SetRendererPlugin(TfToken("HdUcrRendererPlugin")), name + ": renderer loads");
    // After the plugin: choosing it rebuilds the tasks, presentation on. There is no window.
    engine.SetEnablePresentation(false);
    engine.SetRendererSetting(TfToken("ucr:maxSamples"), VtValue(maxSamples));
    engine.SetRendererSetting(TfToken("ucr:noiseThreshold"), VtValue(threshold));
    engine.SetRendererSetting(TfToken("ucr:minSamples"), VtValue(8));
    engine.SetCameraPath(SdfPath("/World/Camera"));
    engine.SetRenderViewport(GfVec4d(0, 0, 160, 120));
    UsdImagingGLRenderParams params;

    int lastSamples = 0;
    bool monotonic = true, inRange = true;
    VtDictionary stats;
    const auto start = std::chrono::steady_clock::now();
    while (std::chrono::steady_clock::now() - start < std::chrono::seconds(120))
    {
        engine.Render(stage->GetPseudoRoot(), params);
        stats = engine.GetRenderStats();
        const int samples = stat<int>(stats, "samples", -1);
        const double percent = stat<double>(stats, "percentDone", -1.0);
        monotonic = monotonic && samples >= lastSamples;
        inRange = inRange && samples <= maxSamples && percent >= 0.0 && percent <= 100.0;
        lastSamples = samples;
        if (engine.IsConverged())
            break;
    }
    check(engine.IsConverged(), name + ": converges");
    check(monotonic, name + ": samples never go down");
    check(inRange, name + ": samples <= maxSamples and percentDone in [0, 100]");
    check(stat<int>(stats, "maxSamples", -1) == maxSamples, name + ": maxSamples reported");
    check(stat<double>(stats, "percentDone", -1.0) == 100.0, name + ": percentDone ends at 100");
    check(stat<bool>(stats, "converged", false), name + ": converged reported");
    const std::string backend = stat<std::string>(stats, "backend", std::string());
    check(backend == "cpu" || backend == "metal" || backend == "optix",
          name + ": the backend that rendered is reported (" + backend + ")");
    const std::string text = stat<std::string>(stats, "progressText", "");
    check(text == std::to_string(stat<int>(stats, "samples", -1)) + "/" + std::to_string(maxSamples),
          name + ": progressText is samples/maxSamples (\"" + text + "\")");
    std::printf("     %s: %d/%d samples, %lld of %lld pixels still sampling, %.2f s\n", name.c_str(),
                stat<int>(stats, "samples", -1), maxSamples,
                (long long)stat<int64_t>(stats, "activePixels", -1),
                (long long)stat<int64_t>(stats, "pixels", -1), stat<double>(stats, "totalClockTime", -1.0));
    return stats;
}

}  // namespace

int main(int argc, char** argv)
{
    if (argc < 2)
    {
        std::fprintf(stderr, "usage: render_stats_test <scene with /World/Camera>\n");
        return 2;
    }
    UsdStageRefPtr stage = UsdStage::Open(argv[1]);
    if (!stage)
    {
        std::fprintf(stderr, "cannot open %s\n", argv[1]);
        return 2;
    }

    // Adaptive sampling off: every pixel takes every sample.
    VtDictionary off = renderToEnd(stage, 32, 0.0f, "threshold 0");
    check(stat<int>(off, "samples", -1) == 32, "threshold 0: all 32 samples taken");
    check(stat<int64_t>(off, "activePixels", -1) == stat<int64_t>(off, "pixels", -2),
          "threshold 0: no pixel stops");

    // A loose threshold: every pixel stops long before the limit.
    VtDictionary on = renderToEnd(stage, 4096, 0.5f, "threshold 0.5");
    check(stat<int>(on, "samples", 4096) < 4096, "threshold 0.5: stops before 4096 samples");
    check(stat<int64_t>(on, "activePixels", -1) == 0, "threshold 0.5: every pixel stopped");

    std::printf("%s\n", failures ? "render stats: FAILED" : "render stats: all passed");
    return failures ? 1 : 0;
}

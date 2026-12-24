// ucr_bench: renders one stage through Hydra as an application would, and says on one line of
// JSON how long it took (docs/PERFORMANCE_PLAN.md, phase 0). tools/bench/bench.py runs it over the
// benchmark stages and makes the numbers of it.
//
// The loop is that of any Hydra application: Render() until the delegate has converged. After
// each call the sample count is read from the delegate's render stats, and each change of it goes
// on a timeline, so that a rate can leave out the first samples.
#include <pxr/base/arch/systemInfo.h>
#include <pxr/base/gf/half.h>
#include <pxr/base/gf/rect2i.h>
#include <pxr/base/gf/vec4f.h>
#include <pxr/base/plug/registry.h>
#include <pxr/base/tf/pathUtils.h>
#include <pxr/base/tf/token.h>
#include <pxr/base/vt/dictionary.h>
#include <pxr/imaging/cameraUtil/framing.h>
#include <pxr/imaging/hd/renderBuffer.h>
#include <pxr/imaging/hd/tokens.h>
#include <pxr/imaging/hdx/tokens.h>
#include <pxr/usd/usd/prim.h>
#include <pxr/usd/usd/stage.h>
#include <pxr/usdImaging/usdImagingGL/engine.h>
#include <pxr/usdImaging/usdImagingGL/renderParams.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <string>
#include <utility>
#include <vector>

PXR_NAMESPACE_USING_DIRECTIVE

namespace {

const char* const kUsage = R"(usage: ucr_bench [options] stage.usd
       ucr_bench --compare image.bin reference.bin

Renders the stage until the delegate has converged and prints one line of JSON: the seconds to
open the stage, to make the engine and to render, and a timeline of [seconds, samples].

  -c, --camera PATH       the camera (default: /World/Camera)
  -r, --resolution WxH    pixels (default: 1280x720)
      --refine LEVEL      how often subdivision surfaces are refined, 0 to 8 (default 2)
      --set NAME=VALUE    a setting of the delegate, with or without the ucr: prefix
      --renderer ID       the Hydra delegate (default: HdUcrRendererPlugin)
  -o, --output FILE       the image as raw floats: two int32 (width, height), then RGBA float32
      --compare A B       no rendering: the relative squared error of image A against B
  -h, --help
)";

using Clock = std::chrono::steady_clock;
double since(Clock::time_point start) { return std::chrono::duration<double>(Clock::now() - start).count(); }

[[noreturn]] void fail(const std::string& message)
{
    std::fprintf(stderr, "ucr_bench: %s\n", message.c_str());
    std::exit(1);
}

int statInt(const VtDictionary& stats, const char* key)
{
    const auto found = stats.find(key);
    if (found == stats.end())
        return -1;
    if (found->second.IsHolding<int>())
        return found->second.UncheckedGet<int>();
    if (found->second.IsHolding<double>())
        return int(found->second.UncheckedGet<double>());
    return -1;
}

// The render stats that are numbers, truth values or short text, as a JSON object.
std::string json(const VtDictionary& stats)
{
    std::string out = "{";
    for (const auto& [key, value] : stats)
    {
        char text[128] = "";
        if (value.IsHolding<int>())
            std::snprintf(text, sizeof text, "%d", value.UncheckedGet<int>());
        else if (value.IsHolding<double>())
            std::snprintf(text, sizeof text, "%.6g", value.UncheckedGet<double>());
        else if (value.IsHolding<float>())
            std::snprintf(text, sizeof text, "%.6g", double(value.UncheckedGet<float>()));
        else if (value.IsHolding<bool>())
            std::snprintf(text, sizeof text, "%s", value.UncheckedGet<bool>() ? "true" : "false");
        else if (value.IsHolding<std::string>() && value.UncheckedGet<std::string>().size() < 100)
            std::snprintf(text, sizeof text, "\"%s\"", value.UncheckedGet<std::string>().c_str());
        else
            continue;
        if (out.size() > 1)
            out += ",";
        out += "\"" + key + "\":" + text;
    }
    return out + "}";
}

// The plugin of this build, unless PXR_PLUGINPATH_NAME has one already (as tools/ucr does).
void findPlugin()
{
    PlugRegistry& registry = PlugRegistry::GetInstance();
    if (registry.GetPluginWithName("hdUcr"))
        return;
    const std::filesystem::path own(TfRealPath(ArchGetExecutablePath()));
    registry.RegisterPlugins((own.parent_path().parent_path() / "plugin" / "usd").string() + "/");
}

struct Image
{
    int width = 0, height = 0;
    std::vector<float> rgba;
};

Image load(const std::string& path)
{
    Image image;
    FILE* file = std::fopen(path.c_str(), "rb");
    if (!file)
        fail("cannot read " + path);
    int32_t size[2] = {0, 0};
    if (std::fread(size, sizeof size, 1, file) == 1 && size[0] > 0 && size[1] > 0)
    {
        image.width = size[0];
        image.height = size[1];
        image.rgba.resize(size_t(size[0]) * size[1] * 4);
        if (std::fread(image.rgba.data(), sizeof(float), image.rgba.size(), file) != image.rgba.size())
            image.rgba.clear();
    }
    std::fclose(file);
    if (image.rgba.empty())
        fail(path + " is not an image of ucr_bench");
    return image;
}

// The mean over the pixels of (image - reference)² / (reference's brightness² + 0.01), without the
// worst thousandth of them: a few fireflies must not decide what a render's noise is.
int compare(const std::string& a, const std::string& b)
{
    const Image image = load(a), reference = load(b);
    if (image.width != reference.width || image.height != reference.height)
        fail("the images differ in size");
    const size_t count = size_t(image.width) * image.height;
    std::vector<double> errors(count);
    double mean = 0.0, referenceMean = 0.0;
    for (size_t p = 0; p < count; ++p)
    {
        double squared = 0.0, brightness = 0.0, own = 0.0;
        for (size_t c = 0; c < 3; ++c)
        {
            const double x = image.rgba[p * 4 + c], r = reference.rgba[p * 4 + c];
            squared += (x - r) * (x - r);
            brightness += r;
            own += x;
        }
        brightness /= 3.0;
        errors[p] = squared / 3.0 / (brightness * brightness + 1e-2);
        mean += own / 3.0;
        referenceMean += brightness;
    }
    std::sort(errors.begin(), errors.end());
    const size_t kept = std::max<size_t>(1, size_t(double(count) * 0.999));
    double sum = 0.0;
    for (size_t p = 0; p < kept; ++p)
        sum += errors[p];
    std::printf("{\"relmse\":%.9g,\"mean\":%.9g,\"reference_mean\":%.9g}\n", sum / double(kept), mean / double(count),
                referenceMean / double(count));
    return 0;
}

void write(HdRenderBuffer* buffer, const std::string& path, int& width, int& height)
{
    buffer->Resolve();
    const HdFormat format = buffer->GetFormat(), component = HdGetComponentFormat(format);
    const size_t channels = HdGetComponentCount(format);
    width = int(buffer->GetWidth());
    height = int(buffer->GetHeight());
    const size_t count = size_t(width) * height;
    std::vector<float> pixels(count * 4, 1.0f);
    if (const void* data = buffer->Map())
    {
        for (size_t p = 0; p < count; ++p)
            for (size_t c = 0; c < channels && c < 4; ++c)
            {
                const size_t at = p * channels + c;
                float v = 0.0f;
                if (component == HdFormatFloat32)
                    v = static_cast<const float*>(data)[at];
                else if (component == HdFormatFloat16)
                    v = float(static_cast<const GfHalf*>(data)[at]);
                else if (component == HdFormatUNorm8)
                    v = float(static_cast<const unsigned char*>(data)[at]) / 255.0f;
                pixels[p * 4 + c] = v;
            }
        buffer->Unmap();
    }
    FILE* file = std::fopen(path.c_str(), "wb");
    if (!file)
        fail("cannot write " + path);
    const int32_t size[2] = {width, height};
    std::fwrite(size, sizeof size, 1, file);
    std::fwrite(pixels.data(), sizeof(float), pixels.size(), file);
    std::fclose(file);
}

}  // namespace

int main(int argc, char** argv)
{
    std::string renderer = "HdUcrRendererPlugin", stagePath, camera = "/World/Camera", output;
    int width = 1280, height = 720, refine = 2;
    std::vector<std::pair<std::string, std::string>> sets;
    for (int i = 1; i < argc; ++i)
    {
        const std::string arg = argv[i];
        const auto next = [&]() -> std::string {
            if (i + 1 >= argc)
                fail(arg + " needs a value (ucr_bench --help)");
            return argv[++i];
        };
        if (arg == "-h" || arg == "--help")
        {
            std::fputs(kUsage, stdout);
            return 0;
        }
        else if (arg == "--compare")
        {
            const std::string a = next(), b = next();
            return compare(a, b);
        }
        else if (arg == "-c" || arg == "--camera")
            camera = next();
        else if (arg == "-o" || arg == "--output")
            output = next();
        else if (arg == "--renderer")
            renderer = next();
        else if (arg == "--refine")
            refine = std::atoi(next().c_str());
        else if (arg == "-r" || arg == "--resolution")
        {
            const std::string text = next();
            if (std::sscanf(text.c_str(), "%dx%d", &width, &height) != 2 || width < 1 || height < 1)
                fail("a resolution is WxH, not " + text);
        }
        else if (arg == "--set")
        {
            const std::string text = next();
            const size_t eq = text.find('=');
            if (eq == std::string::npos)
                fail("--set takes NAME=VALUE, not " + text);
            sets.emplace_back(text.substr(0, eq), text.substr(eq + 1));
        }
        else if (!arg.empty() && arg[0] == '-')
            fail("unknown option " + arg + " (ucr_bench --help)");
        else if (stagePath.empty())
            stagePath = arg;
        else
            fail("one stage at a time: " + arg);
    }
    if (stagePath.empty())
        fail("which stage? (ucr_bench --help)");

    const Clock::time_point opening = Clock::now();
    findPlugin();
    const UsdStageRefPtr stage = UsdStage::Open(stagePath);
    if (!stage)
        fail("cannot open " + stagePath);
    if (!stage->GetPrimAtPath(SdfPath(camera)))
        fail(stagePath + " has no camera " + camera);
    const double openSeconds = since(opening);

    const Clock::time_point making = Clock::now();
    UsdImagingGLEngine::Parameters parameters;
    parameters.rendererPluginId = TfToken(renderer);
    parameters.gpuEnabled = false;  // no OpenGL: the image stays in the delegate's buffers
    auto engine = std::make_unique<UsdImagingGLEngine>(parameters);
    if (engine->GetCurrentRendererId() != parameters.rendererPluginId)
        fail("the delegate " + renderer + " does not start");
    engine->SetEnablePresentation(false);
    // A final frame: the delegate refines one image, with no interactive pass before it.
    engine->SetRendererSetting(HdRenderSettingsTokens->enableInteractive, VtValue(false));
    const UsdImagingGLRendererSettingsList known = engine->GetRendererSettingsList();
    for (const auto& [name, text] : sets)
    {
        const UsdImagingGLRendererSetting* setting = nullptr;
        for (const UsdImagingGLRendererSetting& candidate : known)
            if (candidate.key.GetString() == name || candidate.key.GetString() == "ucr:" + name)
                setting = &candidate;
        if (!setting)
            fail(renderer + " has no setting " + name);
        // Typed like the setting's default.
        VtValue value(text);
        if (setting->defValue.IsHolding<bool>())
            value = VtValue(text == "1" || text == "true");
        else if (setting->defValue.IsHolding<int>())
            value = VtValue(std::atoi(text.c_str()));
        else if (setting->defValue.IsHolding<float>())
            value = VtValue(float(std::atof(text.c_str())));
        engine->SetRendererSetting(setting->key, value);
    }
    engine->SetRendererAov(HdAovTokens->color);
    engine->SetCameraPath(SdfPath(camera));
    engine->SetRenderBufferSize(GfVec2i(width, height));
    engine->SetFraming(CameraUtilFraming(GfRect2i(GfVec2i(0, 0), width, height)));
    const double engineSeconds = since(making);

    UsdImagingGLRenderParams params;
    params.frame = UsdTimeCode::Default();
    params.enableLighting = true;
    params.enableSceneLights = true;
    params.enableSceneMaterials = true;
    params.colorCorrectionMode = HdxColorCorrectionTokens->disabled;
    params.clearColor = GfVec4f(0.0f);
    params.highlight = false;
    params.complexity = 1.0f + 0.1f * float(refine);  // the engine's steps of a level

    // (seconds since the first Render call began, samples) each time the count changes.
    std::vector<std::pair<double, int>> timeline;
    const Clock::time_point rendering = Clock::now();
    double firstCall = 0.0;
    int calls = 0, last = 0;
    bool converged = false;
    while (!converged && since(rendering) < 3600.0)
    {
        const Clock::time_point call = Clock::now();
        engine->Render(stage->GetPseudoRoot(), params);
        if (calls++ == 0)
            firstCall = since(call);
        converged = engine->IsConverged();
        const int now = statInt(engine->GetRenderStats(), "samples");
        if (now != last)
        {
            timeline.emplace_back(since(rendering), now);
            last = now;
        }
    }
    const double renderSeconds = since(rendering);
    const VtDictionary stats = engine->GetRenderStats();

    int bufferWidth = 0, bufferHeight = 0;
    if (!output.empty())
    {
        HdRenderBuffer* buffer = engine->GetAovRenderBuffer(HdAovTokens->color);
        if (!buffer)
            fail("the delegate has no color buffer");
        write(buffer, output, bufferWidth, bufferHeight);
    }

    std::printf("{\"renderer\":\"%s\",\"width\":%d,\"height\":%d,\"open_s\":%.4f,\"engine_s\":%.4f,"
                "\"first_call_s\":%.4f,\"render_s\":%.4f,\"calls\":%d,\"converged\":%s,\"image\":[%d,%d],"
                "\"stats\":%s,\"timeline\":[",
                renderer.c_str(), width, height, openSeconds, engineSeconds, firstCall, renderSeconds, calls,
                converged ? "true" : "false", bufferWidth, bufferHeight, json(stats).c_str());
    for (size_t i = 0; i < timeline.size(); ++i)
        std::printf("%s[%.4f,%d]", i ? "," : "", timeline[i].first, timeline[i].second);
    std::printf("]}\n");
    std::fflush(stdout);
    engine.reset();
    return converged ? 0 : 3;
}

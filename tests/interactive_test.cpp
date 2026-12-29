// The frames shown while something moves (docs/ARCHITECTURE.md §11), through UsdImagingGL:
//  - an interactive frame after moving the camera, moving a prim or editing a material is
//    closer to the converged image than one plain sample per pixel is;
//  - once still, the image converges to what an engine that never moved renders, so nothing of
//    the interactive frames or of the scene's incremental updates is left in it.
//
//   interactive_test <stage> [--camera path] [--size WxH] [--prim path] [--dump prefix]
//                    [--set name=number]... [--measure frames [--references prefix]]
//                    [--settle seconds [--references prefix] [--lens] [--time code]]
//                    [--denoised | --no-denoiser | --light-paths | --blocks]
//
// --set is a render setting of the moving viewport (ucr:<name>). --measure checks nothing: it prints
// how far the last of that many frames of an orbit are from converged images, and their time. The
// converged images are kept in files that start with the prefix, for the next run. --settle does not check
// either: it prints how far the image is from the converged one, over the time since an orbit stopped.
// With --lens the camera prim itself moves, as only that has a lens and a shutter.
// --denoised checks the viewport that is denoised while it converges, --no-denoiser that it is the plain one
// where there is nothing to denoise with. --blocks checks the frames of a change that has no interactive
// frame: the film in blocks of pixels (ucr:interactivePixelSize), which halve until the film itself is shown.
#include "engine.h"

#include <pxr/base/gf/half.h>
#include <pxr/base/gf/matrix4d.h>
#include <pxr/base/gf/rotation.h>
#include <pxr/base/gf/vec3f.h>
#include <pxr/base/gf/vec4d.h>
#include <pxr/base/tf/token.h>
#include <pxr/imaging/hd/renderBuffer.h>
#include <pxr/imaging/hd/tokens.h>
#include <pxr/usd/usd/primRange.h>
#include <pxr/usd/usd/stage.h>
#include <pxr/usd/usdGeom/camera.h>
#include <pxr/usd/usdGeom/gprim.h>
#include <pxr/usd/usdGeom/xformable.h>
#include <pxr/usd/usdLux/lightAPI.h>
#include <pxr/usd/usdShade/materialBindingAPI.h>
#include <pxr/usd/usdShade/shader.h>
#include <pxr/usdImaging/usdImagingGL/engine.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

PXR_NAMESPACE_USING_DIRECTIVE

namespace {

int failures = 0;
int width = 640, height = 360;
std::string dump;
UsdTimeCode timeCode = UsdTimeCode::Default();
std::vector<std::pair<std::string, float>> settings;

struct Image
{
    std::vector<float> rgba;
};

// Mean squared error after a tone curve, so that highlights do not outweigh the rest.
// Only within `region` of it: from and to, across and up, 0 to 1.
double region[4] = {0.0, 0.0, 1.0, 1.0};
double error(const Image& a, const Image& b)
{
    if (a.rgba.size() != b.rgba.size() || a.rgba.empty())
        return 1e9;
    const auto curve = [](float x) { return double(std::max(x, 0.0f)) / (1.0 + std::max(x, 0.0f)); };
    double sum = 0.0;
    size_t count = 0;
    for (size_t i = 0; i < a.rgba.size(); ++i)
    {
        const double x = (double(i / 4 % size_t(width)) + 0.5) / width, y = (double(i / 4 / size_t(width)) + 0.5) / height;
        if (i % 4 == 3 || x < region[0] || y < region[1] || x > region[2] || y > region[3])
            continue;
        ++count;
        const double d = curve(a.rgba[i]) - curve(b.rgba[i]);
        sum += d * d;
    }
    return sum / double(std::max<size_t>(count, 1));
}

void write(const Image& image, const std::string& name)
{
    if (dump.empty() || image.rgba.empty())
        return;
    if (FILE* f = std::fopen((dump + name + ".pfm").c_str(), "wb"))
    {
        std::fprintf(f, "PF\n%d %d\n-1.0\n", width, height);  // bottom-up, as the film
        for (size_t i = 0; i < image.rgba.size(); i += 4)
            std::fwrite(&image.rgba[i], sizeof(float), 3, f);
        std::fclose(f);
    }
}

class Viewport
{
public:
    Viewport(UsdStageRefPtr stage, int maxSamples, bool interactive) : _stage(stage)
    {
        if (!_engine.SetRendererPlugin(TfToken("HdUcrRendererPlugin")))
        {
            std::printf("FAIL the renderer does not load\n");
            ++failures;
        }
        _engine.SetEnablePresentation(false);
        _engine.SetRendererSetting(TfToken("ucr:maxSamples"), VtValue(maxSamples));
        _engine.SetRendererSetting(TfToken("ucr:noiseThreshold"), VtValue(0.0f));
        _engine.SetRendererSetting(TfToken("ucr:interactiveDenoise"), VtValue(interactive));
        _engine.SetRendererSetting(TfToken("ucr:frameBudgetMs"), VtValue(0));
        _engine.SetRendererSetting(TfToken("ucr:viewportDenoise"), VtValue(false));
        _engine.SetRenderViewport(GfVec4d(0, 0, width, height));
    }
    void set(const std::string& name, float value)
    {
        const TfToken key("ucr:" + name);
        const VtValue now = _engine.GetRendererSetting(key);
        _engine.SetRendererSetting(key, now.IsHolding<bool>()  ? VtValue(value != 0.0f)
                                        : now.IsHolding<int>() ? VtValue(int(value))
                                                               : VtValue(value));
    }
    void camera(const GfMatrix4d& view, const GfMatrix4d& projection) { _engine.SetCameraState(view, projection); }
    void cameraPrim(const SdfPath& path) { _engine.SetCameraPath(path); }
    // What else to render beside color, depth and the ids that a viewport has.
    void alsoRender(const std::vector<std::string>& aovs)
    {
        TfTokenVector names{HdAovTokens->color, HdAovTokens->depth, HdAovTokens->primId, HdAovTokens->instanceId,
                            HdAovTokens->elementId};
        for (const std::string& aov : aovs)
            names.emplace_back(aov);
        _engine.SetRendererAovs(names);
    }
    void frame()
    {
        UsdImagingGLRenderParams params;
        params.frame = timeCode;
        _engine.Render(_stage->GetPseudoRoot(), params);
    }
    // Renders until everything made in the background (the upscaler, pipelines) is there. OptiX
    // compiles its pipelines for half a minute each when its cache does not have them, as after a
    // change to the kernels.
    void waitUntilReady()
    {
        for (const auto start = std::chrono::steady_clock::now();
             std::chrono::steady_clock::now() - start < std::chrono::seconds(180);)
        {
            frame();
            const VtDictionary stats = _engine.GetRenderStats();
            const auto work = stats.find("backgroundWork");
            if (work != stats.end() && work->second == VtValue(0))
                return;
        }
        std::printf("FAIL background work does not end\n");
        ++failures;
    }
    // What the statistics call name; -1 where they do not.
    int stat(const char* name) const
    {
        const VtDictionary stats = _engine.GetRenderStats();
        const auto found = stats.find(name);
        return found != stats.end() && found->second.IsHolding<int>() ? found->second.UncheckedGet<int>() : -1;
    }
    void setLightPathsCanWait()
    {
        _engine.SetRendererSetting(TfToken("ucr:interactiveLightPaths"), VtValue(true));
    }
    void setInteractive(bool on) { _engine.SetRendererSetting(HdRenderSettingsTokens->enableInteractive, VtValue(on)); }
    bool converged() const { return _engine.IsConverged(); }
    void converge()
    {
        for (int i = 0; i < 100000; ++i)
        {
            frame();
            if (_engine.IsConverged())
                return;
        }
        std::printf("FAIL does not converge\n");
        ++failures;
    }
    Image image(const TfToken& aov = HdAovTokens->color)
    {
        Image result;
        HdRenderBuffer* buffer = _engine.GetAovRenderBuffer(aov);
        if (!buffer)
            return result;
        buffer->Resolve();
        const void* data = buffer->Map();
        result.rgba.resize(size_t(buffer->GetWidth()) * buffer->GetHeight() * 4);
        for (size_t i = 0; i < result.rgba.size(); ++i)
            result.rgba[i] = buffer->GetFormat() == HdFormatFloat16Vec4 ? float(static_cast<const GfHalf*>(data)[i])
                                                                        : static_cast<const float*>(data)[i];
        buffer->Unmap();
        return result;
    }
    // The first component of an AOV's pixels, whatever its format.
    std::vector<float> plane(const TfToken& aov)
    {
        std::vector<float> result;
        HdRenderBuffer* buffer = _engine.GetAovRenderBuffer(aov);
        if (!buffer)
            return result;
        buffer->Resolve();
        const void* data = buffer->Map();
        const size_t components = HdGetComponentCount(buffer->GetFormat());
        const HdFormat type = HdGetComponentFormat(buffer->GetFormat());
        result.resize(size_t(buffer->GetWidth()) * buffer->GetHeight());
        for (size_t p = 0; p < result.size(); ++p)
            result[p] = type == HdFormatFloat16 ? float(static_cast<const GfHalf*>(data)[p * components])
                        : type == HdFormatInt32 ? float(static_cast<const int32_t*>(data)[p * components])
                                                : static_cast<const float*>(data)[p * components];
        buffer->Unmap();
        return result;
    }

private:
    UsdStageRefPtr _stage;
    UsdImagingGLEngine _engine{ucrEngineParameters()};
};

}  // namespace

int main(int argc, char** argv)
{
    std::string stagePath, camera = "/World/Camera", primPath, references;
    int measured = 0;
    double playFrom = std::nan(""), atMost = 0.0;
    double settled = 0.0;
    bool denoised = false, noDenoiser = false, lens = false, lightPaths = false, blocks = false;
    for (int i = 1; i < argc; ++i)
    {
        const std::string arg = argv[i];
        if (arg == "--camera" && i + 1 < argc)
            camera = argv[++i];
        else if (arg == "--size" && i + 1 < argc)
            std::sscanf(argv[++i], "%dx%d", &width, &height);
        else if (arg == "--prim" && i + 1 < argc)
            primPath = argv[++i];
        else if (arg == "--dump" && i + 1 < argc)
            dump = argv[++i];
        else if (arg == "--measure" && i + 1 < argc)
            measured = std::atoi(argv[++i]);
        else if (arg == "--settle" && i + 1 < argc)
            settled = std::atof(argv[++i]);
        else if (arg == "--denoised")
            denoised = true;
        else if (arg == "--lens")
            lens = true;
        else if (arg == "--time" && i + 1 < argc)
            timeCode = UsdTimeCode(std::atof(argv[++i]));
        else if (arg == "--play" && i + 1 < argc)
            timeCode = UsdTimeCode(playFrom = std::atof(argv[++i]));
        else if (arg == "--at-most" && i + 1 < argc)
            atMost = std::atof(argv[++i]);
        else if (arg == "--region" && i + 1 < argc)
            std::sscanf(argv[++i], "%lf,%lf,%lf,%lf", &region[0], &region[1], &region[2], &region[3]);
        else if (arg == "--light-paths")
            lightPaths = true;
        else if (arg == "--no-denoiser")
            noDenoiser = true;
        else if (arg == "--blocks")
            blocks = true;
        else if (arg == "--references" && i + 1 < argc)
            references = argv[++i];
        else if (arg == "--set" && i + 1 < argc)
        {
            const std::string setting = argv[++i];
            const size_t equals = setting.find('=');
            settings.emplace_back(setting.substr(0, equals), float(std::atof(setting.c_str() + equals + 1)));
        }
        else
            stagePath = arg;
    }
    UsdStageRefPtr stage = stagePath.empty() ? nullptr : UsdStage::Open(stagePath);
    const UsdGeomCamera cam(stage ? stage->GetPrimAtPath(SdfPath(camera)) : UsdPrim());
    if (!cam)
    {
        std::fprintf(stderr, "usage: interactive_test <stage> [--camera path] [--size WxH] [--prim path] [--dump prefix]\n"
                             "                        [--set name=number]... [--measure frames [--references prefix]\n"
                             "                            [--play from] [--at-most error]] [--region x0,y0,x1,y1]\n"
                             "                        [--settle seconds [--references prefix] [--lens] [--time code]]\n"
                             "                        [--denoised | --no-denoiser | --light-paths | --blocks]\n");
        return 2;
    }
    stage->SetEditTarget(stage->GetSessionLayer());

    // The prim that moves, and a surface colour to edit.
    UsdGeomXformable moved(primPath.empty() ? UsdPrim() : stage->GetPrimAtPath(SdfPath(primPath)));
    UsdShadeInput edited;
    for (const UsdPrim& prim : stage->Traverse())
    {
        if (!prim.IsA<UsdGeomGprim>())
            continue;
        if (!moved)
            moved = UsdGeomXformable(prim);
        const UsdShadeMaterial material = UsdShadeMaterialBindingAPI(prim).ComputeBoundMaterial();
        for (const TfToken& context : {TfToken("mtlx"), TfToken()})
        {
            const UsdShadeShader surface = material ? material.ComputeSurfaceSource(context) : UsdShadeShader();
            for (const char* name : {"base_color", "diffuseColor"})
            {
                const UsdShadeInput input = surface ? surface.GetInput(TfToken(name)) : UsdShadeInput();
                if (!edited && input && !input.HasConnectedSource())
                    edited = input;
            }
        }
    }

    GfFrustum frustum = cam.GetCamera(timeCode).GetFrustum();
    const GfRange2d window = frustum.GetWindow();
    frustum.SetWindow(GfRange2d(GfVec2d(window.GetMin()[0], window.GetMin()[0] * height / width),
                                GfVec2d(window.GetMax()[0], window.GetMax()[0] * height / width)));
    const GfMatrix4d view = frustum.ComputeViewMatrix(), projection = frustum.ComputeProjectionMatrix();
    // A turn about what the camera looks at, t in frames.
    const GfVec3d target = frustum.ComputeLookAtPoint();
    const GfMatrix4d toWorld = view.GetInverse();
    const double distance = [&] {
        const double d = cam.GetCamera(UsdTimeCode::Default()).GetFocusDistance();
        return d > 0.0 ? d : (target - frustum.GetPosition()).GetLength();
    }();
    const auto orbit = [&](double t) {
        const GfMatrix4d back = GfMatrix4d().SetTranslate(GfVec3d(0, 0, distance));
        const GfMatrix4d forth = GfMatrix4d().SetTranslate(GfVec3d(0, 0, -distance));
        return (forth * GfMatrix4d().SetRotate(GfRotation(GfVec3d(0, 1, 0), 0.4 * t)) * back * toWorld).GetInverse();
    };

    if ((denoised || noDenoiser) && !lightPaths)
    {
        const auto check = [](bool ok, const std::string& what) {
            std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
            failures += ok ? 0 : 1;
        };
        constexpr int kFew = 16;
        const GfMatrix4d there = orbit(12);
        const auto still = [&](int samples, bool denoise, bool interactive = true) {
            Viewport viewport(stage, samples, false);
            viewport.set("viewportDenoise", denoise ? 1.0f : 0.0f);
            viewport.setInteractive(interactive);
            viewport.camera(there, projection);
            viewport.converge();
            return std::make_pair(viewport.image(), viewport.stat("denoisedSamples"));
        };
        const auto [raw, rawSamples] = still(kFew, false);
        const auto [clean, cleanSamples] = still(kFew, true);
        check(rawSamples == 0, "nothing is denoised when the setting is off");
        if (noDenoiser)
        {
            std::printf("     %.2e from the plain one, %d samples denoised\n", error(clean, raw), cleanSamples);
            // Gathering the guides for it rounds a few pixels differently under -ffast-math.
            check(cleanSamples == 0 && error(clean, raw) < 1e-10, "without a denoiser the image is the plain one");
            return failures ? 1 : 0;
        }
        const Image reference = still(2048, false).first;
        const double before = error(raw, reference), after = error(clean, reference);
        std::printf("     %d samples: error %.2e, denoised %.2e\n", kFew, before, after);
        check(cleanSamples == kFew, "the finished image is denoised from all samples");
        check(after < 0.5 * before, "denoised it is closer to the converged one");
        bool sameAlpha = clean.rgba.size() == raw.rgba.size();
        for (size_t i = 3; sameAlpha && i < raw.rgba.size(); i += 4)
            sameAlpha = clean.rgba[i] == raw.rgba[i];
        check(sameAlpha, "its alpha is untouched");
        const auto [finalImage, finalSamples] = still(kFew, true, false);
        // Background pipeline specialization can switch mid-render under -ffast-math, rounding a
        // few pixels by ~1 ULP; a denoised frame differs by ~1e-3, so < 1e-10 proves no denoising.
        check(finalSamples == 0 && error(finalImage, raw) < 1e-10, "a final render is not denoised");

        // An orbit that stops now and then, a few frames each time, so that images are still being
        // denoised when the camera goes on: none may turn up later.
        Viewport live(stage, kFew, true);
        live.set("viewportDenoise", 1.0f);
        live.camera(view, projection);
        live.waitUntilReady();
        live.converge();
        for (int i = 0; i <= 12; ++i)
        {
            live.camera(orbit(i), projection);
            for (int k = 0; k < (i % 3 == 0 && i < 12 ? 9 + i : 1); ++k)
                live.frame();
        }
        // From the first denoised image on, none is worse than a plain one of all the samples.
        double worst = 0.0;
        int images = 0;
        for (int i = 0; i < 100000 && !live.converged(); ++i)
        {
            live.frame();
            if (live.stat("denoisedSamples") <= 0)
                continue;
            worst = std::max(worst, error(live.image(), reference));
            ++images;
        }
        std::printf("     %d images after the orbit, error at most %.2e\n", images, worst);
        check(images > 0 && worst < before, "every denoised image after an orbit is of the new view");
        const double late = error(live.image(), clean);
        std::printf("     finished after the orbit: %.2e from the one without\n", late);
        check(late < 1e-7, "the finished image does not depend on what was shown before");
        std::printf("%s\n", failures ? "denoised viewport: FAILED" : "denoised viewport: all passed");
        return failures ? 1 : 0;
    }

    if (lightPaths)
    {
        const auto check = [](bool ok, const std::string& what) {
            std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
            failures += ok ? 0 : 1;
        };
        const std::string reflected = "lpe:C<R[SG]>.*[LO]";
        const auto start = [&](Viewport& viewport, bool canWait, const std::vector<std::string>& aovs) {
            viewport.set("viewportDenoise", denoised ? 1.0f : 0.0f);
            if (canWait)
                viewport.setLightPathsCanWait();
            viewport.alsoRender(aovs);
            viewport.camera(view, projection);
            viewport.waitUntilReady();
            viewport.converge();
        };
        const auto sum = [](const Image& image, size_t channel) {
            double total = 0.0;
            for (size_t i = channel; i < image.rgba.size(); i += 4)
                total += double(std::abs(image.rgba[i]));
            return total;
        };
        const auto move = [&](Viewport& viewport) {
            for (int i = 1; i <= 6; ++i)
            {
                viewport.camera(orbit(i), projection);
                viewport.frame();
            }
        };
        constexpr int kFew = 32;
        Viewport plain(stage, kFew, true), waits(stage, kFew, true), asks(stage, kFew, true), more(stage, kFew, true);
        start(plain, false, {});
        start(waits, true, {reflected});
        start(asks, false, {reflected});
        start(more, true, {reflected, "albedo"});
        const TfToken aov(reflected);
        check(sum(waits.image(aov), 0) > 0.0 && sum(waits.image(aov), 3) > 0.0, "a still image has the light path");
        for (Viewport* viewport : {&plain, &waits, &asks, &more})
            move(*viewport);
        // Of the film in blocks of pixels, that is, which is no sample of the image yet.
        check(plain.stat("samples") == 0 && sum(asks.image(aov), 3) > 0.0,
              "with a light path every frame while moving is of the film");
        check(sum(more.image(aov), 3) > 0.0, "and with another AOV too");
        check(waits.stat("samples") == 0, "but not if the application says that it can wait");
        const double off = error(waits.image(), plain.image());
        std::printf("     %.2e from the frame without a light path\n", off);
        check(off < 1e-10, "the moving frame is the one there is without");
        check(sum(waits.image(aov), 0) == 0.0 && sum(waits.image(aov), 3) == 0.0,
              "the light path is empty then, its alpha too");
        // On the way to the finished image the two belong together: a light path is there from the first image that
        // is no moving frame any more.
        bool found = false;
        for (int i = 0; i < 100000 && !waits.converged(); ++i)
        {
            waits.frame();
            const bool has = sum(waits.image(aov), 3) > 0.0;
            check(!found || has, "it stays once it is there");
            found = found || has;
            if (failures)
                break;
        }
        check(found, "it comes when nothing moves");
        Viewport fresh(stage, kFew, false);
        fresh.set("viewportDenoise", denoised ? 1.0f : 0.0f);
        fresh.alsoRender({reflected});
        fresh.camera(orbit(6), projection);
        fresh.converge();
        const double late = error(waits.image(aov), fresh.image(aov)), lateColor = error(waits.image(), fresh.image());
        std::printf("     finished: %.2e and %.2e from a fresh render\n", late, lateColor);
        check(late < 1e-7 && lateColor < 1e-7, "the finished images are those of a fresh render");
        std::printf("%s\n", failures ? "light paths while moving: FAILED" : "light paths while moving: all passed");
        return failures ? 1 : 0;
    }

    if (blocks)
    {
        const auto check = [](bool ok, const std::string& what) {
            std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
            failures += ok ? 0 : 1;
        };
        // Whether every pixel is as the first of the block of so many pixels that it is in.
        const auto inBlocks = [](const std::vector<float>& values, size_t components, int block) {
            if (values.size() != size_t(width) * size_t(height) * components)
                return false;
            for (int y = 0; y < height; ++y)
                for (int x = 0; x < width; ++x)
                    for (size_t c = 0; c < components; ++c)
                        if (values[(size_t(y) * width + x) * components + c] !=
                            values[(size_t(y / block * block) * width + x / block * block) * components + c])
                            return false;
            return true;
        };
        constexpr int kSize = 8, kFew = 8;
        const GfMatrix4d there = orbit(3);
        Viewport fresh(stage, kFew, false);
        fresh.alsoRender({});
        fresh.camera(there, projection);
        fresh.frame();
        check(fresh.stat("samples") == 1, "the first image of all is the film's");
        fresh.converge();
        const Image expected = fresh.image();
        const std::vector<float> ids = fresh.plane(HdAovTokens->primId);

        Viewport live(stage, kFew, false);
        live.set("interactivePixelSize", float(kSize));
        live.alsoRender({});
        live.camera(view, projection);
        live.converge();
        live.camera(there, projection);
        for (int size = kSize; size > 1; size /= 2)
        {
            live.frame();
            const std::string name = std::to_string(size) + "x" + std::to_string(size);
            const Image shown = live.image();
            write(shown, "blocks" + std::to_string(size));
            check(live.stat("samples") == 0 && !live.converged(), "a frame in blocks is no sample of the image");
            check(inBlocks(shown.rgba, 4, size) && !inBlocks(shown.rgba, 4, size * 2),
                  "its colour is in blocks of " + name);
            const std::vector<float> shownIds = live.plane(HdAovTokens->primId);
            check(inBlocks(live.plane(HdAovTokens->depth), 1, size) && inBlocks(shownIds, 1, size),
                  "and so are its depth and ids");
            // A block shows a place inside it: its prim is one the image has there.
            size_t all = 0, found = 0;
            for (int y = 0; y < height && shownIds.size() == ids.size(); y += size)
                for (int x = 0; x < width; x += size, ++all)
                {
                    bool inside = false;
                    for (int v = y; v < std::min(y + size, height) && !inside; ++v)
                        for (int u = x; u < std::min(x + size, width) && !inside; ++u)
                            inside = ids[size_t(v) * width + u] == shownIds[size_t(y) * width + x];
                    found += inside ? 1 : 0;
                }
            std::printf("     %zu of %zu blocks show a prim that is in them\n", found, all);
            check(all > 0 && double(found) > 0.97 * double(all), "the blocks of " + name + " are where the image is");
        }
        live.frame();
        check(live.stat("samples") == 1 && !inBlocks(live.image().rgba, 4, 2), "after the last comes the film");
        live.converge();
        const double late = error(live.image(), expected);
        std::printf("     finished: %.2e from a fresh render\n", late);
        check(late < 1e-7, "the finished image is that of a fresh render");

        // With time to spare the blocks are over within the frame.
        live.set("frameBudgetMs", 60000.0f);
        live.converge();
        live.camera(view, projection);
        live.frame();
        check(live.stat("samples") > 0, "a frame that has the time is the film's already");

        Viewport fine(stage, kFew, false);
        fine.set("interactivePixelSize", 1.0f);
        fine.camera(view, projection);
        fine.converge();
        fine.camera(there, projection);
        fine.frame();
        check(fine.stat("samples") == 1, "at a pixel size of 1 there are no blocks");
        Viewport last(stage, kFew, false);
        last.set("interactivePixelSize", float(kSize));
        last.setInteractive(false);
        last.camera(view, projection);
        last.converge();
        last.camera(there, projection);
        last.frame();
        check(last.stat("samples") == 1, "nor in a final render");
        std::printf("%s\n", failures ? "blocks of pixels: FAILED" : "blocks of pixels: all passed");
        return failures ? 1 : 0;
    }

    constexpr int kFrames = 24, kSamples = 64, kReferenceSamples = 1024;
    Viewport live(stage, kSamples, true);
    for (const auto& [name, value] : settings)
        live.set(name, value);
    live.camera(view, projection);
    live.waitUntilReady();
    live.converge();

    if (settled > 0.0)
    {
        constexpr int kBefore = 12;
        const UsdGeomXformable cameraPrim(cam);
        const GfMatrix4d toParent =
            cameraPrim.ComputeParentToWorldTransform(UsdTimeCode::Default()).GetInverse();
        const UsdGeomXformOp cameraPlace = lens ? cameraPrim.MakeMatrixXform() : UsdGeomXformOp();
        const auto look = [&](Viewport& viewport, int i) {
            if (!lens)
                return viewport.camera(orbit(i), projection);
            cameraPlace.Set(orbit(i).GetInverse() * toParent);
            viewport.cameraPrim(cam.GetPath());
        };
        for (int i = 1; i <= kBefore; ++i)
        {
            look(live, i);
            live.frame();
        }
        // Reading an image does not count as time.
        std::vector<std::pair<double, Image>> shown;
        std::vector<double> times;
        double now = 0.0, next = 0.025;
        bool done = false;
        while (!done)
        {
            const auto start = std::chrono::steady_clock::now();
            live.frame();
            times.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
            now += times.back();
            done = live.converged() || now >= settled;
            if (now >= next || done)
            {
                shown.emplace_back(now, live.image());
                while (next <= now)
                    next *= 2.0;
            }
        }
        Image reference;
        reference.rgba.resize(shown.back().second.rgba.size());
        const std::string file = references + "settle.raw";
        FILE* kept = references.empty() ? nullptr : std::fopen(file.c_str(), "rb");
        const bool have =
            kept && std::fread(reference.rgba.data(), sizeof(float), reference.rgba.size(), kept) == reference.rgba.size();
        if (kept)
            std::fclose(kept);
        if (!have)
        {
            Viewport fine(stage, 8192, false);
            fine.set("seed", 1);
            look(fine, kBefore);
            fine.converge();
            reference = fine.image();
            if (FILE* keep = references.empty() ? nullptr : std::fopen(file.c_str(), "wb"))
            {
                std::fwrite(reference.rgba.data(), sizeof(float), reference.rgba.size(), keep);
                std::fclose(keep);
            }
        }
        for (size_t i = 0; i < shown.size(); ++i)
        {
            std::printf("%7.0f ms  error %.3f e-4\n", shown[i].first * 1e3, 1e4 * error(shown[i].second, reference));
            write(shown[i].second, "settle" + std::to_string(i));
        }
        write(reference, "settle_reference");
        std::sort(times.begin(), times.end());
        std::printf("frames: median %.1f ms, longest %.1f ms, %s\n", times[times.size() / 2] * 1e3, times.back() * 1e3,
                    live.converged() ? "converged" : "still converging");
        return 0;
    }

    if (measured > 0)
    {
        // One frame first that asks for what only these settings need.
        // With --play the camera stands still and the time goes on.
        const bool plays = !std::isnan(playFrom);
        const auto look = [&](Viewport& viewport, int i) {
            if (plays)
                timeCode = UsdTimeCode(playFrom + i);
            else
                viewport.camera(orbit(i ? double(i) : 0.01), projection);
        };
        look(live, 0);
        live.frame();
        live.waitUntilReady();
        std::vector<double> times;
        std::vector<std::pair<int, Image>> shown;
        for (int i = 1; i <= measured; ++i)
        {
            look(live, i);
            const auto start = std::chrono::steady_clock::now();
            live.frame();
            times.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
            if (i > measured / 2 && i % 4 == 0)
                shown.emplace_back(i, live.image());
        }
        Viewport converged(stage, kReferenceSamples, false);
        converged.camera(view, projection);
        double sum = 0.0, light = 0.0, expected = 0.0;
        for (const auto& [i, image] : shown)
        {
            const std::string file = references + std::to_string(i) + ".raw";
            Image reference;
            reference.rgba.resize(image.rgba.size());
            FILE* kept = references.empty() ? nullptr : std::fopen(file.c_str(), "rb");
            const bool have =
                kept && std::fread(reference.rgba.data(), sizeof(float), reference.rgba.size(), kept) == reference.rgba.size();
            if (kept)
                std::fclose(kept);
            if (!have)
            {
                look(converged, i);
                converged.converge();
                reference = converged.image();
                if (FILE* keep = references.empty() ? nullptr : std::fopen(file.c_str(), "wb"))
                {
                    std::fwrite(reference.rgba.data(), sizeof(float), reference.rgba.size(), keep);
                    std::fclose(keep);
                }
            }
            sum += error(image, reference);
            for (size_t k = 0; k < image.rgba.size(); ++k)
                if (k % 4 != 3)
                {
                    light += image.rgba[k];
                    expected += reference.rgba[k];
                }
            if (i == shown.back().first)
            {
                write(image, "measure");
                write(reference, "measure_reference");
            }
        }
        std::sort(times.begin(), times.end());
        std::printf("error %.6f over %zu frames, brightness %.4f of the converged, %.2f ms a frame\n",
                    sum / double(shown.size()), shown.size(), light / expected, times[times.size() / 2]);
        if (atMost > 0.0 && !(sum <= atMost * double(shown.size())))
        {
            std::printf("FAIL more than %.6f\n", atMost);
            ++failures;
        }
        return failures ? 1 : 0;
    }

    const auto compare = [&](const std::string& name, const GfMatrix4d& atView, const std::function<void(int)>& move) {
        for (int i = 1; i <= kFrames; ++i)
        {
            move(i);
            live.frame();
        }
        const Image moving = live.image();
        live.converge();
        const Image still = live.image();

        Viewport fresh(stage, kSamples, false);
        fresh.camera(atView, projection);
        fresh.converge();
        const Image expected = fresh.image();
        Viewport one(stage, 1, false);
        one.camera(atView, projection);
        one.converge();
        const Image noisy = one.image();
        Viewport converged(stage, kReferenceSamples, false);
        converged.camera(atView, projection);
        converged.converge();
        const Image reference = converged.image();
        write(moving, name + "_moving");
        write(noisy, name + "_noisy");
        write(reference, name + "_reference");

        const double a = error(moving, reference), b = error(noisy, reference), c = error(still, expected);
        // Where one sample has no noise, the lower resolution is all there is to see.
        const bool better = a < std::max(0.5 * b, 5e-4), same = c < 1e-7;
        std::printf("%s %-10s moving: error %.6f, one plain sample %.6f (%.1f dB better)\n", better ? "ok  " : "FAIL",
                    name.c_str(), a, b, 10.0 * std::log10(b / std::max(a, 1e-12)));
        std::printf("%s %-10s still: differs from a fresh render by %.2e\n", same ? "ok  " : "FAIL", name.c_str(), c);
        failures += (better ? 0 : 1) + (same ? 0 : 1);
    };

    compare("camera", orbit(kFrames), [&](int i) { live.camera(orbit(i), projection); });
    const GfMatrix4d at = orbit(kFrames);
    if (moved)
    {
        GfMatrix4d base(1.0);
        bool resets = false;
        moved.GetLocalTransformation(&base, &resets);
        const UsdGeomXformOp op = moved.MakeMatrixXform();
        compare("transform", at, [&](int i) {
            op.Set(base * GfMatrix4d().SetTranslate(GfVec3d(0.0015 * distance * i, 0, 0)));
        });
    }
    if (edited)
        compare("material", at, [&](int i) { edited.Set(GfVec3f(0.8f, 0.03f * float(i), 0.1f)); });
    // A light's intensity and place.
    for (const UsdPrim& prim : stage->Traverse())
        if (prim.HasAPI<UsdLuxLightAPI>() && !prim.IsA<UsdGeomGprim>())
        {
            const UsdAttribute intensity = UsdLuxLightAPI(prim).GetIntensityAttr();
            float base = 1.0f;
            intensity.Get(&base);
            const UsdGeomXformable xformable(prim);
            GfMatrix4d place(1.0);
            bool resets = false;
            xformable.GetLocalTransformation(&place, &resets);
            const UsdGeomXformOp op = xformable.MakeMatrixXform();
            compare("light", at, [&](int i) {
                intensity.Set(base * (1.0f + 0.04f * float(i)));
                op.Set(GfMatrix4d().SetRotate(GfRotation(GfVec3d(0, 1, 0), double(i))) * place);
            });
            break;
        }
    std::printf("%s\n", failures ? "interactive frames: FAILED" : "interactive frames: all passed");
    return failures ? 1 : 0;
}

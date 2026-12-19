// The frames shown while something moves (docs/ARCHITECTURE.md §11), through UsdImagingGL:
//  - an interactive frame after moving the camera, moving a prim or editing a material is
//    closer to the converged image than one plain sample per pixel is;
//  - once still, the image converges to what an engine that never moved renders, so nothing of
//    the interactive frames or of the scene's incremental updates is left in it.
//
//   interactive_test <stage> [--camera path] [--size WxH] [--prim path] [--dump prefix]
//                    [--set name=number]... [--measure frames [--references prefix]]
//
// --set is a render setting of the moving viewport (ucr:<name>). --measure checks nothing: it prints
// how far the last of that many frames of an orbit are from converged images, and their time. The
// converged images are kept in files that start with the prefix, for the next run.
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
std::vector<std::pair<std::string, float>> settings;

struct Image
{
    std::vector<float> rgba;
};

// Mean squared error after a tone curve, so that highlights do not outweigh the rest.
double error(const Image& a, const Image& b)
{
    if (a.rgba.size() != b.rgba.size() || a.rgba.empty())
        return 1e9;
    const auto curve = [](float x) { return double(std::max(x, 0.0f)) / (1.0 + std::max(x, 0.0f)); };
    double sum = 0.0;
    for (size_t i = 0; i < a.rgba.size(); ++i)
    {
        if (i % 4 == 3)
            continue;
        const double d = curve(a.rgba[i]) - curve(b.rgba[i]);
        sum += d * d;
    }
    return sum / double(a.rgba.size() / 4 * 3);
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
    void frame() { _engine.Render(_stage->GetPseudoRoot(), UsdImagingGLRenderParams()); }
    // Renders until everything made in the background (the upscaler, pipelines) is there.
    void waitUntilReady()
    {
        for (const auto start = std::chrono::steady_clock::now();
             std::chrono::steady_clock::now() - start < std::chrono::seconds(60);)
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
    Image image()
    {
        Image result;
        HdRenderBuffer* buffer = _engine.GetAovRenderBuffer(HdAovTokens->color);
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

private:
    UsdStageRefPtr _stage;
    UsdImagingGLEngine _engine;
};

}  // namespace

int main(int argc, char** argv)
{
    std::string stagePath, camera = "/World/Camera", primPath, references;
    int measured = 0;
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
                             "                        [--set name=number]... [--measure frames [--references prefix]]\n");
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

    GfFrustum frustum = cam.GetCamera(UsdTimeCode::Default()).GetFrustum();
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

    constexpr int kFrames = 24, kSamples = 64, kReferenceSamples = 1024;
    Viewport live(stage, kSamples, true);
    for (const auto& [name, value] : settings)
        live.set(name, value);
    live.camera(view, projection);
    live.waitUntilReady();
    live.converge();

    if (measured > 0)
    {
        // One frame first that asks for what only these settings need.
        live.camera(orbit(0.01), projection);
        live.frame();
        live.waitUntilReady();
        std::vector<double> times;
        std::vector<std::pair<int, Image>> shown;
        for (int i = 1; i <= measured; ++i)
        {
            live.camera(orbit(i), projection);
            const auto start = std::chrono::steady_clock::now();
            live.frame();
            times.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
            if (i > measured / 2 && i % 4 == 0)
                shown.emplace_back(i, live.image());
        }
        Viewport converged(stage, kReferenceSamples, false);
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
                converged.camera(orbit(i), projection);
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
        return 0;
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

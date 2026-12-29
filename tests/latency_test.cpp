// How long an interactive edit takes to show, through UsdImagingGL as an application renders:
// the first image, moving the camera, moving a prim, editing a material parameter, and playing the
// timeline with --play first:last. Prints the
// median and worst time of each; with --check, fails when one is over its budget
// (docs/ARCHITECTURE.md §11).
//
//   latency_test <stage> --camera /World/Camera --size 1280x720 --check
#include "engine.h"

#include <pxr/base/gf/camera.h>
#include <pxr/base/gf/frustum.h>
#include <pxr/base/gf/matrix4d.h>
#include <pxr/base/gf/range2d.h>
#include <pxr/base/gf/rotation.h>
#include <pxr/base/gf/vec3f.h>
#include <pxr/base/gf/vec4d.h>
#include <pxr/base/tf/token.h>
#include <pxr/base/vt/dictionary.h>
#include <pxr/usd/usd/prim.h>
#include <pxr/usd/usd/primRange.h>
#include <pxr/usd/usd/stage.h>
#include <pxr/usd/usdGeom/camera.h>
#include <pxr/usd/usdGeom/gprim.h>
#include <pxr/usd/usdGeom/xformCommonAPI.h>
#include <pxr/usd/usdGeom/xformable.h>
#include <pxr/usd/usdShade/materialBindingAPI.h>
#include <pxr/usd/usdShade/shader.h>
#include <pxr/usdImaging/usdImagingGL/engine.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

PXR_NAMESPACE_USING_DIRECTIVE

namespace {

using Clock = std::chrono::steady_clock;

int failures = 0;

double ms(Clock::time_point since)
{
    return std::chrono::duration<double, std::milli>(Clock::now() - since).count();
}

double stat(const VtDictionary& stats, const char* key)
{
    auto it = stats.find(key);
    if (it == stats.end())
        return -1.0;
    const VtValue value = VtValue::Cast<double>(it->second);
    return value.IsHolding<double>() ? value.UncheckedGet<double>() : -1.0;
}

struct Times
{
    std::vector<double> frame, scene, device;

    static double median(std::vector<double> v)
    {
        if (v.empty())
            return -1.0;
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
    }
};

}  // namespace

int main(int argc, char** argv)
{
    std::string stagePath, camera = "/World/Camera", primPath;
    int width = 1280, height = 720, frames = 20;
    bool check = false;
    double playFirst = 0.0, playLast = -1.0;
    int pixelSize = 0;  // ucr:interactivePixelSize, 0 its default
    double firstBudget = 500.0;  // ms for the first image
    for (int i = 1; i < argc; ++i)
    {
        const std::string arg = argv[i];
        if (arg == "--camera" && i + 1 < argc)
            camera = argv[++i];
        else if (arg == "--size" && i + 1 < argc)
            std::sscanf(argv[++i], "%dx%d", &width, &height);
        else if (arg == "--frames" && i + 1 < argc)
            frames = std::max(1, std::atoi(argv[++i]));
        else if (arg == "--prim" && i + 1 < argc)
            primPath = argv[++i];
        else if (arg == "--play" && i + 1 < argc)
            std::sscanf(argv[++i], "%lf:%lf", &playFirst, &playLast);
        else if (arg == "--pixel-size" && i + 1 < argc)
            pixelSize = std::atoi(argv[++i]);
        else if (arg == "--first-image" && i + 1 < argc)
            firstBudget = std::atof(argv[++i]);
        else if (arg == "--check")
            check = true;
        else
            stagePath = arg;
    }
    UsdStageRefPtr stage = stagePath.empty() ? nullptr : UsdStage::Open(stagePath);
    if (!stage)
    {
        std::fprintf(stderr, "usage: latency_test <stage> [--camera path] [--prim path] [--size WxH] [--pixel-size n] [--frames n] [--play first:last] [--first-image ms] [--check]\n");
        return 2;
    }
    // Edits go to the session layer; nothing is saved.
    stage->SetEditTarget(stage->GetSessionLayer());

    // The prim to move and the shader to edit: the first gprim, and the first one whose bound
    // material's surface has a colour that is not connected.
    UsdGeomXformable moved(primPath.empty() ? UsdPrim() : stage->GetPrimAtPath(SdfPath(primPath)));
    UsdShadeInput edited;
    for (const UsdPrim& prim : stage->Traverse())
    {
        if (!prim.IsA<UsdGeomGprim>())
            continue;
        if (!moved)
            moved = UsdGeomXformable(prim);
        if (!edited)
        {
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
        if (moved && edited)
            break;
    }

    const auto start = Clock::now();
    UsdImagingGLEngine engine{ucrEngineParameters()};
    if (!engine.SetRendererPlugin(TfToken("HdUcrRendererPlugin")))
    {
        std::fprintf(stderr, "FAIL the renderer does not load\n");
        return 1;
    }
    engine.SetEnablePresentation(false);
    if (pixelSize > 0)
        engine.SetRendererSetting(TfToken("ucr:interactivePixelSize"), VtValue(pixelSize));
    engine.SetRenderViewport(GfVec4d(0, 0, width, height));
    GfMatrix4d view(1.0), projection(1.0);
    GfFrustum frustum;
    if (const UsdGeomCamera cam{stage->GetPrimAtPath(SdfPath(camera))})
        frustum = cam.GetCamera(UsdTimeCode::Default()).GetFrustum();
    else
    {
        std::fprintf(stderr, "no camera at %s\n", camera.c_str());
        return 2;
    }
    frustum.SetWindow(GfRange2d(GfVec2d(frustum.GetWindow().GetMin()[0], frustum.GetWindow().GetMin()[0] * height / width),
                                GfVec2d(frustum.GetWindow().GetMax()[0], frustum.GetWindow().GetMax()[0] * height / width)));
    view = frustum.ComputeViewMatrix();
    projection = frustum.ComputeProjectionMatrix();
    engine.SetCameraState(view, projection);

    UsdImagingGLRenderParams params;
    auto frame = [&](Times* times) {
        const auto t = Clock::now();
        engine.Render(stage->GetPseudoRoot(), params);
        if (times)
        {
            times->frame.push_back(ms(t));
            const VtDictionary stats = engine.GetRenderStats();
            times->scene.push_back(stat(stats, "sceneUpdateMs"));
            times->device.push_back(stat(stats, "deviceUpdateMs"));
        }
    };
    auto report = [&](const char* name, const Times& t, double budget, double sceneBudget) {
        const double f = Times::median(t.frame), s = Times::median(t.scene), d = Times::median(t.device);
        const bool over = (budget > 0.0 && f > budget) || (sceneBudget > 0.0 && s + d > sceneBudget);
        std::printf("%s %-14s frame %8.2f ms (worst %8.2f)  scene %7.2f ms  device %7.2f ms%s\n",
                    check && over ? "FAIL" : "ok  ", name, f, *std::max_element(t.frame.begin(), t.frame.end()), s, d,
                    over ? "  over budget" : "");
        if (check && over)
            ++failures;
    };

    Times first;
    frame(&first);
    first.frame[0] = ms(start);  // with the renderer's start
    report("first image", first, firstBudget, 0.0);
    // Until everything made in the background is there; the edits are then measured as they
    // are from the second on.
    for (const auto t = Clock::now(); ms(t) < 60000.0 && stat(engine.GetRenderStats(), "backgroundWork") != 0.0;)
        frame(nullptr);

    Times still;
    for (int i = 0; i < frames && !engine.IsConverged(); ++i)
        frame(&still);
    if (!still.frame.empty())
        report("accumulating", still, 0.0, 0.0);

    Times orbit;
    for (int i = 0; i < frames; ++i)
    {
        const GfMatrix4d turn = GfMatrix4d().SetRotate(GfRotation(GfVec3d(0, 1, 0), 0.5 * (i + 1)));
        engine.SetCameraState(view * turn, projection);
        frame(&orbit);
    }
    report("camera", orbit, 50.0, 0.0);
    engine.SetCameraState(view, projection);
    frame(nullptr);

    if (moved)
    {
        const GfMatrix4d base = [&] {
            GfMatrix4d m(1.0);
            bool resets = false;
            moved.GetLocalTransformation(&m, &resets);
            return m;
        }();
        const UsdGeomXformOp op = moved.MakeMatrixXform();
        Times t;
        for (int i = 0; i < frames; ++i)
        {
            op.Set(base * GfMatrix4d().SetTranslate(GfVec3d(0, 0.01 * (i + 1), 0)));
            frame(&t);
        }
        report("transform", t, 50.0, 5.0);
    }
    if (edited)
    {
        Times t;
        for (int i = 0; i < frames; ++i)
        {
            edited.Set(GfVec3f(0.02f * float(i), 0.5f, 0.3f));
            frame(&t);
        }
        report("material", t, 50.0, 5.0);
    }
    else
        std::printf("     material       no unconnected surface colour in this stage\n");
    if (playLast > playFirst)
    {
        params.frame = playFirst;
        frame(nullptr);
        Times t;
        for (double time = playFirst + 1.0; time <= playLast; time += 1.0)
        {
            params.frame = time;
            frame(&t);
        }
        report("playback", t, 50.0, 5.0);
    }
    return failures ? 1 : 0;
}

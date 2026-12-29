// The exposure of a camera. A white Lambertian plane under a white dome has, by its direct light alone,
// the dome's radiance: an image of it is the camera's exposure scale, which UsdGeomCamera gives as
//     time * iso * 2^exposure * responsivity / (100 * fStop^2).
// The image and its light path AOVs are scaled by it; coverage, depth and what a surface is are not.
// And an image is of what the camera shows: lights four times as bright through a camera two stops
// down give the image of the lights as they were, also where indirect light is clamped and where
// pixels stop as their noise allows.
#include "engine.h"

#include <pxr/base/gf/half.h>
#include <pxr/base/gf/vec4d.h>
#include <pxr/base/tf/stringUtils.h>
#include <pxr/base/tf/token.h>
#include <pxr/imaging/hd/renderBuffer.h>
#include <pxr/imaging/hd/tokens.h>
#include <pxr/imaging/hd/types.h>
#include <pxr/usd/sdf/layer.h>
#include <pxr/usd/sdf/path.h>
#include <pxr/usd/usd/attribute.h>
#include <pxr/usd/usd/prim.h>
#include <pxr/usd/usd/stage.h>
#include <pxr/usdImaging/usdImagingGL/engine.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <map>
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

// A camera above a white plane, looking down, with the given attributes, and whatever lights it.
std::string sceneText(const std::string& camera, const std::string& rest)
{
    return R"(#usda 1.0
(
    defaultPrim = "World"
    upAxis = "Y"
)
def Xform "World"
{
    def Camera "Camera"
    {
        float focalLength = 50
        float2 clippingRange = (1, 100)
)" + camera + R"(
        double3 xformOp:translate = (0, 20, 0)
        float xformOp:rotateX = -90
        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateX"]
    }
    def Mesh "Plane" (
        prepend apiSchemas = ["MaterialBindingAPI"]
    )
    {
        rel material:binding = </World/White>
        int[] faceVertexCounts = [4]
        int[] faceVertexIndices = [0, 1, 2, 3]
        point3f[] points = [(-50, 0, -50), (-50, 0, 50), (50, 0, 50), (50, 0, -50)]
    }
    def Material "White"
    {
        token outputs:mtlx:surface.connect = </World/White/Surface.outputs:out>
        def Shader "Surface"
        {
            uniform token info:id = "ND_open_pbr_surface_surfaceshader"
            color3f inputs:base_color = (1, 1, 1)
            float inputs:specular_weight = 0
            token outputs:out
        }
    }
)" + rest + "\n}\n";
}

const char* const kDome = R"(    def DomeLight "Dome"
    {
        float inputs:intensity = 1
    }
)";

struct Image
{
    std::vector<float> data;
    int components = 0;
    size_t pixels() const { return components ? data.size() / size_t(components) : 0u; }
    double mean(int component = 0) const
    {
        double sum = 0.0;
        for (size_t p = 0; p < pixels(); ++p)
            sum += double(data[p * size_t(components) + size_t(component)]);
        return pixels() ? sum / double(pixels()) : -1.0;
    }
};

struct Frame
{
    std::map<std::string, Image> aovs;
    const Image& operator[](const std::string& name) const
    {
        static const Image none;
        const auto found = aovs.find(name);
        return found == aovs.end() ? none : found->second;
    }
};

// Done to the next render's stage once it has an image: the frame is that of the image after it.
std::function<void(const UsdStageRefPtr&)> gEdit;

Frame render(const std::string& scene, const std::vector<std::string>& aovs = {"color"},
             const std::map<std::string, VtValue>& settings = {})
{
    SdfLayerRefPtr layer = SdfLayer::CreateAnonymous(".usda");
    layer->ImportFromString(scene);
    UsdStageRefPtr stage = UsdStage::Open(layer);

    Frame frame;
    UsdImagingGLEngine engine{ucrEngineParameters()};
    if (!engine.SetRendererPlugin(TfToken("HdUcrRendererPlugin")))
    {
        check(false, "the renderer loads");
        return frame;
    }
    engine.SetEnablePresentation(false);
    engine.SetRendererSetting(TfToken("ucr:maxSamples"), VtValue(64));
    engine.SetRendererSetting(TfToken("ucr:noiseThreshold"), VtValue(0.0f));
    engine.SetRendererSetting(TfToken("ucr:maxBounces"), VtValue(1));
    engine.SetRendererSetting(TfToken("ucr:interactiveDenoise"), VtValue(false));
    for (const auto& [name, value] : settings)
        engine.SetRendererSetting(TfToken(name), value);
    engine.SetCameraPath(SdfPath("/World/Camera"));
    engine.SetRenderViewport(GfVec4d(0, 0, 64, 48));
    TfTokenVector names;
    for (const std::string& name : aovs)
        names.emplace_back(name);
    engine.SetRendererAovs(names);
    for (int image = 0; image < (gEdit ? 2 : 1); ++image)
    {
        if (image == 1)
            gEdit(stage);
        for (int i = 0; i < 100000 && (i == 0 || !engine.IsConverged()); ++i)
            engine.Render(stage->GetPseudoRoot(), UsdImagingGLRenderParams());
    }
    gEdit = nullptr;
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
        image.components = int(HdGetComponentCount(buffer->GetFormat()));
        image.data.resize(size_t(buffer->GetWidth()) * buffer->GetHeight() * size_t(image.components));
        const HdFormat type = HdGetComponentFormat(buffer->GetFormat());
        for (size_t i = 0; i < image.data.size(); ++i)
            image.data[i] = type == HdFormatFloat16 ? float(static_cast<const GfHalf*>(data)[i])
                                                    : static_cast<const float*>(data)[i];
        buffer->Unmap();
        frame.aovs[name.GetString()] = std::move(image);
    }
    return frame;
}

void expect(const std::string& name, double got, double expected, double tolerance = 0.002)
{
    const double error = std::fabs(got - expected) / std::max(std::fabs(expected), 1e-6);
    check(error <= tolerance, TfStringPrintf("%-44s expected %.5f, got %.5f", name.c_str(), expected, got));
}

// The image of a camera with the given attributes under the dome.
void expectScale(const std::string& name, const std::string& camera, double scale,
                 const std::map<std::string, VtValue>& settings = {})
{
    expect(name, render(sceneText(camera, kDome), {"color"}, settings)["color"].mean(), scale);
}

// How far two images are apart at most, relative to each value, and in how many values.
struct Apart
{
    double most = 0.0;
    size_t values = 0;
    bool comparable = false;
};

Apart apart(const Image& a, const Image& b)
{
    Apart result;
    result.comparable = !a.data.empty() && a.data.size() == b.data.size();
    for (size_t i = 0; result.comparable && i < a.data.size(); ++i)
    {
        const double d = std::fabs(double(a.data[i]) - double(b.data[i])) / (1e-3 + std::fabs(double(a.data[i])));
        result.most = std::max(result.most, d);
        result.values += d > 1e-4;
    }
    return result;
}

// A small bright lamp over the plane beside a shiny ball and a wall: light that comes by way of them
// is bright in few paths, which is what the clamp cuts and what keeps a pixel sampling.
std::string roomText(const std::string& camera, double intensity)
{
    return sceneText(camera, R"(    def SphereLight "Lamp"
    {
        float inputs:intensity = )" + std::to_string(intensity) + R"(
        float inputs:radius = 0.05
        double3 xformOp:translate = (0.5, 1.5, 0)
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }
    def Sphere "Ball" (
        prepend apiSchemas = ["MaterialBindingAPI"]
    )
    {
        rel material:binding = </World/Shiny>
        double radius = 1
        double3 xformOp:translate = (-1.5, 1, 0)
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }
    def Mesh "Wall" (
        prepend apiSchemas = ["MaterialBindingAPI"]
    )
    {
        rel material:binding = </World/White>
        int[] faceVertexCounts = [4]
        int[] faceVertexIndices = [0, 1, 2, 3]
        point3f[] points = [(3, 0, -4), (3, 0, 4), (3, 4, 4), (3, 4, -4)]
    }
    def Material "Shiny"
    {
        token outputs:mtlx:surface.connect = </World/Shiny/Surface.outputs:out>
        def Shader "Surface"
        {
            uniform token info:id = "ND_open_pbr_surface_surfaceshader"
            color3f inputs:base_color = (0.9, 0.6, 0.3)
            float inputs:base_metalness = 1
            float inputs:specular_roughness = 0.15
            token outputs:out
        }
    }
)");
}

constexpr double kLamp = 20000.0;

void sameImage(const std::string& name, const std::map<std::string, VtValue>& settings, bool toTheValue = true)
{
    const std::vector<std::string> aovs = {"color", "sampleCount"};
    const Frame exposed = render(roomText("        float exposure = -2\n", 4.0 * kLamp), aovs, settings);
    const Frame unexposed = render(roomText("", kLamp), aovs, settings);
    const Image &bright = exposed["color"], &plain = unexposed["color"];
    const Apart d = apart(plain, bright), samples = apart(unexposed["sampleCount"], exposed["sampleCount"]);
    const double a = plain.mean(), b = bright.mean();
    if (toTheValue)
        check(d.comparable && samples.comparable && a > 0.01 && d.values == 0 && samples.values == 0,
              TfStringPrintf("%-44s %zu values differ, at most %.2g, and %zu sample counts (means %.5f, %.5f)",
                             name.c_str(), d.values, d.most, samples.values, a, b));
    else
        check(d.comparable && a > 0.01 && std::fabs(a - b) < 0.02 * a,
              TfStringPrintf("%-44s means %.5f, %.5f", name.c_str(), a, b));
}

}  // namespace

int main()
{
    expectScale("no exposure", "", 1.0);
    expectScale("exposure 1", "        float exposure = 1\n", 2.0);
    expectScale("exposure -2", "        float exposure = -2\n", 0.25);
    expectScale("iso 400", "        float exposure:iso = 400\n", 4.0);
    expectScale("time 1/2", "        float exposure:time = 0.5\n", 0.5);
    expectScale("f-stop 2", "        float exposure:fStop = 2\n", 0.25);
    expectScale("responsivity 3", "        float exposure:responsivity = 3\n", 3.0);
    // The lens's f-stop, which blurs, is not the exposure's.
    expectScale("f-stop of the lens", "        float fStop = 4\n        float focusDistance = 20\n", 1.0);
    const std::string all = "        float exposure = 1\n        float exposure:iso = 200\n"
                            "        float exposure:time = 0.25\n        float exposure:fStop = 2\n"
                            "        float exposure:responsivity = 2\n";
    expectScale("all of them", all, 2.0 * 0.25 * 200.0 * 2.0 / (100.0 * 4.0));
    expectScale("not compensated", all, 1.0, {{"ucr:exposureCompensation", VtValue(false)}});

    gEdit = [](const UsdStageRefPtr& stage) {
        stage->GetPrimAtPath(SdfPath("/World/Camera")).GetAttribute(TfToken("exposure")).Set(3.0f);
    };
    expectScale("exposure edited", "        float exposure = 1\n", 8.0);

    // What a path carries to the image is exposed, in each of its AOVs; what the camera's ray found is not.
    {
        const std::vector<std::string> aovs = {"color", "lpe:C.*[LO]", "lpe:C<RD>[LO]", "albedo", "depth"};
        const Frame plain = render(sceneText("", kDome), aovs);
        const Frame exposed = render(sceneText("        float exposure = 2\n", kDome), aovs);
        expect("AOVs: the image", exposed["color"].mean(), 4.0);
        expect("AOVs: its coverage", exposed["color"].mean(3), 1.0);
        expect("AOVs: all paths", exposed["lpe:C.*[LO]"].mean(), 4.0);
        expect("AOVs: diffuse paths", exposed["lpe:C<RD>[LO]"].mean(), 4.0);
        expect("AOVs: their coverage", exposed["lpe:C<RD>[LO]"].mean(3), 1.0);
        expect("AOVs: albedo", exposed["albedo"].mean(), plain["albedo"].mean(), 1e-6);
        expect("AOVs: albedo is the plane's", exposed["albedo"].mean(), 1.0);
        expect("AOVs: depth", exposed["depth"].mean(), plain["depth"].mean(), 1e-6);
    }

    // A debug view shows values, not light.
    {
        const std::map<std::string, VtValue> view = {{"ucr:debugView", VtValue(std::string("baseColor"))}};
        const double plain = render(sceneText("", kDome), {"color"}, view)["color"].mean();
        expect("debug view", render(sceneText("        float exposure = 2\n", kDome), {"color"}, view)["color"].mean(),
               plain, 1e-6);
    }

    // Two stops down and four times the light: the same image, to the value.
    const std::map<std::string, VtValue> bounces = {{"ucr:maxBounces", VtValue(4)}, {"ucr:maxSamples", VtValue(32)}};
    std::map<std::string, VtValue> unclamped = bounces, adaptive = bounces, guided = bounces;
    unclamped["ucr:clampIndirect"] = VtValue(0.0f);
    adaptive["ucr:noiseThreshold"] = VtValue(0.05f);
    adaptive["ucr:minSamples"] = VtValue(8);
    adaptive["ucr:maxSamples"] = VtValue(128);
    guided["ucr:pathGuiding"] = VtValue(true);
    guided["ucr:maxSamples"] = VtValue(256);
    sameImage("same image, indirect light not clamped", unclamped);
    sameImage("same image, indirect light clamped", bounces);
    sameImage("same image, pixels stop by their noise", adaptive);
    // Guided paths learn from each other on many threads: no two images of them are the same.
    sameImage("same image, guided", guided, false);
    // The clamp and the noise do change this image: the cases above are of something.
    {
        const std::string room = roomText("", kLamp);
        const Image clamped = render(room, {"color"}, bounces)["color"];
        const double free = render(room, {"color"}, unclamped)["color"].mean();
        check(free > 1.01 * clamped.mean(),
              TfStringPrintf("%-44s %.5f against %.5f", "the clamp cuts light here", clamped.mean(), free));
        const Image counts = render(room, {"color", "sampleCount"}, adaptive)["sampleCount"];
        const auto [least, most] = std::minmax_element(counts.data.begin(), counts.data.end());
        check(!counts.data.empty() && *least < *most,
              TfStringPrintf("%-44s after %.0f to %.0f samples", "pixels stop at different times here",
                             counts.data.empty() ? 0.0 : double(*least), counts.data.empty() ? 0.0 : double(*most)));
    }

    std::printf(failures ? "exposure: %d failed\n" : "exposure: all passed\n", failures);
    return failures ? 1 : 0;
}

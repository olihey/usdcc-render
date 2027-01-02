// A camera's back plates (UsdGeomBackPlateAPI): an image on a card that goes with the camera, at its focus
// distance and as large as its view there, moved, turned and scaled about its middle by its tweaks.
// Where it is in the frame is compared with the card OpenUSD's own scene index makes of a plate
// (HdsiBackPlateSceneIndex), seen along the rays of the camera; what it shows with the image's values.
// A plate is behind all that is rendered, whatever its distance, is not exposed, lights nothing, and a
// camera that shows one shows no dome.
#include "engine.h"

#include <pxr/base/gf/camera.h>
#include <pxr/base/gf/frustum.h>
#include <pxr/base/gf/half.h>
#include <pxr/base/gf/matrix4d.h>
#include <pxr/base/gf/ray.h>
#include <pxr/base/gf/vec2d.h>
#include <pxr/base/gf/vec3d.h>
#include <pxr/base/gf/vec4d.h>
#include <pxr/base/tf/stringUtils.h>
#include <pxr/base/tf/token.h>
#include <pxr/base/vt/array.h>
#include <pxr/imaging/hd/primvarsSchema.h>
#include <pxr/imaging/hd/renderBuffer.h>
#include <pxr/imaging/hd/sceneIndex.h>
#include <pxr/imaging/hd/tokens.h>
#include <pxr/imaging/hd/types.h>
#include <pxr/imaging/hd/xformSchema.h>
#include <pxr/imaging/hdsi/backPlateSceneIndex.h>
#include <pxr/imaging/hio/image.h>
#include <pxr/imaging/hio/types.h>
#include <pxr/usd/sdf/layer.h>
#include <pxr/usd/sdf/path.h>
#include <pxr/usd/usd/attribute.h>
#include <pxr/usd/usd/prim.h>
#include <pxr/usd/usd/stage.h>
#include <pxr/usd/usdGeom/camera.h>
#include <pxr/usdImaging/usdImaging/sceneIndices.h>
#include <pxr/usdImaging/usdImaging/stageSceneIndex.h>
#include <pxr/usdImaging/usdImagingGL/engine.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <functional>
#include <map>
#include <string>
#include <vector>

PXR_NAMESPACE_USING_DIRECTIVE

namespace {

int failures = 0;
const int kWidth = 64, kHeight = 48;

void check(bool ok, const std::string& what)
{
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok)
        ++failures;
}

using Color = std::array<double, 3>;

// A Radiance .hdr of linear values, its first row the top one.
void writeHdr(const std::string& path, int width, int height, const std::function<Color(int col, int row)>& at)
{
    std::ofstream out(path, std::ios::binary);
    out << "#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y " << height << " +X " << width << "\n";
    for (int row = 0; row < height; ++row)
        for (int col = 0; col < width; ++col)
        {
            const Color c = at(col, row);
            unsigned char rgbe[4] = {0, 0, 0, 0};
            if (const double most = std::max(c[0], std::max(c[1], c[2])); most > 1e-32)
            {
                int e;
                const double m = std::frexp(most, &e) * 256.0 / most;
                for (int i = 0; i < 3; ++i)
                    rgbe[i] = (unsigned char)(c[size_t(i)] * m);
                rgbe[3] = (unsigned char)(e + 128);
            }
            out.write(reinterpret_cast<const char*>(rgbe), 4);
        }
}

// A .png of so many channels of 8 bits, its first row the top one.
void writePng(const std::string& path, int width, int height, int channels,
              const std::function<int(int col, int row, int channel)>& at)
{
    std::vector<unsigned char> data(size_t(width) * size_t(height) * size_t(channels));
    for (int row = 0; row < height; ++row)
        for (int col = 0; col < width; ++col)
            for (int c = 0; c < channels; ++c)
                data[(size_t(row) * size_t(width) + size_t(col)) * size_t(channels) + size_t(c)] =
                    (unsigned char)at(col, row, c);
    HioImage::StorageSpec spec;
    spec.width = width;
    spec.height = height;
    spec.depth = 1;
    spec.format = channels == 1   ? HioFormatUNorm8
                  : channels == 2 ? HioFormatUNorm8Vec2
                  : channels == 3 ? HioFormatUNorm8Vec3
                                  : HioFormatUNorm8Vec4;
    spec.flipped = false;
    spec.data = data.data();
    HioImageSharedPtr image = HioImage::OpenForWriting(path);
    check(image && image->Write(spec), "wrote " + path);
}

// The four colours of the image most cases show, a quarter each.
const Color kTopLeft = {0.0, 0.0, 1.0}, kTopRight = {2.0, 2.0, 2.0}, kBottomLeft = {1.0, 0.0, 0.0},
            kBottomRight = {0.0, 1.0, 0.0};

Color quarter(double u, double v)
{
    return v > 0.5 ? (u < 0.5 ? kTopLeft : kTopRight) : (u < 0.5 ? kBottomLeft : kBottomRight);
}

const char* const kQuarters = "back_plate_test_quarters.hdr";

// A camera with the lens all cases have: its view is 4.8 wide and 3.6 high at its focus distance of 10.
std::string cameraText(const std::string& name, const std::string& schemas, const std::string& attributes,
                       const std::string& place = "(3, 2, 12)", const std::string& turn = "(-10, 15, 5)")
{
    return "    def Camera \"" + name + "\"" +
           (schemas.empty() ? std::string() : " (\n        prepend apiSchemas = [" + schemas + "]\n    )") +
           "\n    {\n"
           "        float focalLength = 50\n"
           "        float horizontalAperture = 24\n"
           "        float verticalAperture = 18\n"
           "        float focusDistance = 10\n"
           "        float2 clippingRange = (0.1, 1000)\n" +
           attributes + "        double3 xformOp:translate = " + place + "\n        float3 xformOp:rotateXYZ = " + turn +
           "\n        uniform token[] xformOpOrder = [\"xformOp:translate\", \"xformOp:rotateXYZ\"]\n    }\n";
}

std::string sceneText(const std::string& prims)
{
    return "#usda 1.0\n(\n    defaultPrim = \"World\"\n    upAxis = \"Y\"\n)\ndef Xform \"World\"\n{\n" + prims + "}\n";
}

const std::string kPlate = "\"BackPlateAPI:plate\"";

std::string image(const std::string& file, const std::string& plate = "plate")
{
    return "        asset backPlate:" + plate + ":image = @" + file + "@\n";
}

// The camera of most cases, with one plate of the four colours and whatever else is said of it.
std::string plateScene(const std::string& attributes = {}, const std::string& rest = {})
{
    return sceneText(cameraText("Camera", kPlate, image(kQuarters) + attributes) + rest);
}

struct Image
{
    std::vector<float> data;  // RGBA, rows from the bottom
    bool empty() const { return data.size() != size_t(kWidth) * size_t(kHeight) * 4u; }
    const float* at(int x, int y) const { return &data[(size_t(y) * size_t(kWidth) + size_t(x)) * 4u]; }
    // The mean of the pixels from (x0, y0) up to, not with, (x1, y1).
    std::array<double, 4> mean(int x0 = 0, int y0 = 0, int x1 = kWidth, int y1 = kHeight) const
    {
        std::array<double, 4> sum = {0.0, 0.0, 0.0, 0.0};
        if (empty())
            return {-1.0, -1.0, -1.0, -1.0};
        for (int y = y0; y < y1; ++y)
            for (int x = x0; x < x1; ++x)
                for (size_t c = 0; c < 4; ++c)
                    sum[c] += double(at(x, y)[c]) / double((x1 - x0) * (y1 - y0));
        return sum;
    }
};

// Done to the next render's stage once it has an image: the image is the one after it.
std::function<void(const UsdStageRefPtr&)> gEdit;

UsdStageRefPtr open(const std::string& scene)
{
    SdfLayerRefPtr layer = SdfLayer::CreateAnonymous(".usda");
    layer->ImportFromString(scene);
    return UsdStage::Open(layer);
}

Image render(const std::string& scene, const std::map<std::string, VtValue>& settings = {},
             const std::string& camera = "/World/Camera")
{
    UsdStageRefPtr stage = open(scene);
    Image result;
    UsdImagingGLEngine engine{ucrEngineParameters()};
    if (!engine.SetRendererPlugin(TfToken("HdUcrRendererPlugin")))
    {
        check(false, "the renderer loads");
        return result;
    }
    engine.SetEnablePresentation(false);
    engine.SetRendererSetting(TfToken("ucr:maxSamples"), VtValue(64));
    engine.SetRendererSetting(TfToken("ucr:noiseThreshold"), VtValue(0.0f));
    engine.SetRendererSetting(TfToken("ucr:maxBounces"), VtValue(1));
    engine.SetRendererSetting(TfToken("ucr:interactiveDenoise"), VtValue(false));
    for (const auto& [name, value] : settings)
        engine.SetRendererSetting(TfToken(name), value);
    engine.SetCameraPath(SdfPath(camera));
    engine.SetRenderViewport(GfVec4d(0, 0, kWidth, kHeight));
    engine.SetRendererAovs({HdAovTokens->color});
    for (int pass = 0; pass < (gEdit ? 2 : 1); ++pass)
    {
        if (pass == 1)
            gEdit(stage);
        for (int i = 0; i < 100000 && (i == 0 || !engine.IsConverged()); ++i)
            engine.Render(stage->GetPseudoRoot(), UsdImagingGLRenderParams());
    }
    gEdit = nullptr;
    HdRenderBuffer* buffer = engine.GetAovRenderBuffer(HdAovTokens->color);
    if (!buffer || buffer->GetWidth() != unsigned(kWidth) || buffer->GetHeight() != unsigned(kHeight) ||
        HdGetComponentCount(buffer->GetFormat()) != 4)
    {
        check(false, "has an image of four channels");
        return result;
    }
    buffer->Resolve();
    const void* data = buffer->Map();
    result.data.resize(size_t(kWidth) * size_t(kHeight) * 4u);
    const HdFormat type = HdGetComponentFormat(buffer->GetFormat());
    for (size_t i = 0; i < result.data.size(); ++i)
        result.data[i] =
            type == HdFormatFloat16 ? float(static_cast<const GfHalf*>(data)[i]) : static_cast<const float*>(data)[i];
    buffer->Unmap();
    return result;
}

void expect(const std::string& name, const std::array<double, 4>& got, const Color& color, double alpha,
            double tolerance = 0.01)
{
    const double want[4] = {color[0], color[1], color[2], alpha};
    bool ok = true;
    for (size_t c = 0; c < 4; ++c)
        ok = ok && std::fabs(got[c] - want[c]) <= tolerance * std::max(1.0, std::fabs(want[c]));
    check(ok, TfStringPrintf("%-52s expected (%.3f, %.3f, %.3f, %.3f), got (%.3f, %.3f, %.3f, %.3f)", name.c_str(),
                             want[0], want[1], want[2], want[3], got[0], got[1], got[2], got[3]));
}

// The four quarters of a frame, each without what is near its edges.
void expectQuarters(const std::string& name, const Image& image, const Color& topLeft, const Color& topRight,
                    const Color& bottomLeft, const Color& bottomRight, double alpha = 1.0)
{
    expect(name + ", top left", image.mean(3, 30, 26, 45), topLeft, alpha);
    expect(name + ", top right", image.mean(38, 30, 61, 45), topRight, alpha);
    expect(name + ", bottom left", image.mean(3, 3, 26, 18), bottomLeft, alpha);
    expect(name + ", bottom right", image.mean(38, 3, 61, 18), bottomRight, alpha);
}

// The card OpenUSD's scene index makes of a camera's plate: its corners in the world, which have the
// image's (1, 1), (0, 1), (0, 0) and (1, 0).
bool referenceCard(const UsdStageRefPtr& stage, const std::string& camera, GfVec3d corners[4])
{
    UsdImagingCreateSceneIndicesInfo info;
    const UsdImagingSceneIndices indices = UsdImagingCreateSceneIndices(info);
    const HdSceneIndexBaseRefPtr plates = HdsiBackPlateSceneIndex::New(indices.finalSceneIndex);
    indices.stageSceneIndex->SetStage(stage);
    const HdSceneIndexPrim mesh = plates->GetPrim(SdfPath(camera).AppendChild(TfToken("plate")).AppendChild(TfToken("mesh")));
    if (!mesh.dataSource)
        return false;
    const HdSampledDataSourceHandle points =
        HdPrimvarsSchema::GetFromParent(mesh.dataSource).GetPrimvar(HdTokens->points).GetPrimvarValue();
    const HdMatrixDataSourceHandle matrix = HdXformSchema::GetFromParent(mesh.dataSource).GetMatrix();
    if (!points || !matrix || !points->GetValue(0.0f).IsHolding<VtVec3fArray>())
        return false;
    const VtVec3fArray local = points->GetValue(0.0f).UncheckedGet<VtVec3fArray>();
    if (local.size() != 4)
        return false;
    for (size_t i = 0; i < 4; ++i)
        corners[i] = matrix->GetTypedValue(0.0f).Transform(GfVec3d(local[i]));
    return true;
}

// Where the ray through a place of the frame (pixels, from the bottom left) meets the card, as the image's
// u and v.
bool cardAt(const GfFrustum& frustum, const GfVec3d corners[4], double x, double y, double* u, double* v)
{
    const GfRay ray = frustum.ComputeRay(GfVec2d(2.0 * x / kWidth - 1.0, 2.0 * y / kHeight - 1.0));
    static const double us[4] = {1.0, 0.0, 0.0, 1.0}, vs[4] = {1.0, 1.0, 0.0, 0.0};
    for (const auto& [a, b, c] : {std::array<size_t, 3>{0, 1, 2}, std::array<size_t, 3>{0, 2, 3}})
    {
        double distance = 0.0;
        GfVec3d weights;
        if (ray.Intersect(corners[a], corners[b], corners[c], &distance, &weights) && distance > 0.0)
        {
            *u = weights[0] * us[a] + weights[1] * us[b] + weights[2] * us[c];
            *v = weights[0] * vs[a] + weights[1] * vs[b] + weights[2] * vs[c];
            return true;
        }
    }
    return false;
}

// The image of a scene whose plate has the four colours, against OpenUSD's card of the plate of one camera
// seen through another (or the same): each pixel that is not at an edge of the card or between two colours.
void compare(const std::string& name, const std::string& scene, const std::string& plateCamera = "/World/Camera",
             const std::string& camera = "/World/Camera", int atLeast = 200)
{
    const Image image = render(scene, {}, camera);
    const UsdStageRefPtr stage = open(scene);
    GfVec3d corners[4];
    if (image.empty() || !referenceCard(stage, plateCamera, corners))
    {
        check(false, name + ": has an image and a card of OpenUSD's");
        return;
    }
    const GfFrustum frustum = UsdGeomCamera(stage->GetPrimAtPath(SdfPath(camera))).GetCamera(UsdTimeCode::Default()).GetFrustum();
    int on = 0, off = 0, wrong = 0;
    for (int y = 0; y < kHeight; ++y)
        for (int x = 0; x < kWidth; ++x)
        {
            double u = 0.0, v = 0.0;
            const bool inside = cardAt(frustum, corners, x + 0.5, y + 0.5, &u, &v);
            // At an edge of the card: a pixel and a half to a side, or to a corner, is on the other side of it.
            bool edge = false;
            for (int k = 0; k < 9; ++k)
            {
                double u2, v2;
                edge = edge ||
                       cardAt(frustum, corners, x + 0.5 + 1.5 * (k % 3 - 1), y + 0.5 + 1.5 * (k / 3 - 1), &u2, &v2) != inside;
            }
            if (edge || (inside && (std::fabs(u - 0.5) < 0.1 || std::fabs(v - 0.5) < 0.1)))
                continue;
            const Color color = inside ? quarter(u, v) : Color{0.0, 0.0, 0.0};
            const double want[4] = {color[0], color[1], color[2], inside ? 1.0 : 0.0};
            bool same = true;
            for (size_t c = 0; c < 4; ++c)
                same = same && std::fabs(double(image.at(x, y)[c]) - want[c]) <= 0.02;
            wrong += same ? 0 : 1;
            (inside ? on : off) += 1;
        }
    check(wrong == 0 && on >= atLeast,
          TfStringPrintf("%-52s %d pixels on OpenUSD's card and %d off it, %d of them other than expected", name.c_str(),
                         on, off, wrong));
}

std::string square(const std::string& name, double half, double z, const std::string& more = {})
{
    return "    def Mesh \"" + name + "\"\n    {\n        int[] faceVertexCounts = [4]\n"
           "        int[] faceVertexIndices = [0, 1, 2, 3]\n        point3f[] points = [(" +
           TfStringPrintf("%g, %g, %g), (%g, %g, %g), (%g, %g, %g), (%g, %g, %g", -half, -half, z, half, -half, z, half,
                          half, z, -half, half, z) +
           ")]\n        uniform bool doubleSided = 1\n" + more + "    }\n";
}

void geometry()
{
    compare("a plate fills the frame", plateScene());
    compare("scaled", plateScene("        float2 backPlate:plate:scale:tweak = (0.5, 0.75)\n"));
    compare("moved", plateScene("        float3 backPlate:plate:translate:tweak = (1, -0.5, -4)\n"));
    compare("turned about z", plateScene("        float3 backPlate:plate:rotateXYZ:tweak = (0, 0, 30)\n"));
    compare("turned about x", plateScene("        float3 backPlate:plate:rotateXYZ:tweak = (50, 0, 0)\n"));
    compare("turned about y", plateScene("        float3 backPlate:plate:rotateXYZ:tweak = (0, -40, 0)\n"));
    compare("turned about all three, moved and scaled",
            plateScene("        float3 backPlate:plate:rotateXYZ:tweak = (25, 35, 15)\n"
                       "        float3 backPlate:plate:translate:tweak = (-0.4, 0.3, 2)\n"
                       "        float2 backPlate:plate:scale:tweak = (0.6, 0.9)\n"));
    compare("a focus distance of 4", plateScene("        float focusDistance = 4\n"));
    compare("a focus distance of 4, moved back",
            plateScene("        float focusDistance = 4\n        float3 backPlate:plate:translate:tweak = (0, 0, -4)\n"));
    compare("an orthographic camera", plateScene("        token projection = \"orthographic\"\n"
                                                 "        float2 backPlate:plate:scale:tweak = (0.8, 0.5)\n"));
    // One camera's plate that all cameras see, through another that stands behind it and to its side.
    const std::string other = cameraText("Other", kPlate, image(kQuarters) + "        float focusDistance = 6\n"
                                                              "        token backPlate:plate:plateVisibility = \"all\"\n",
                                         "(4, 2.5, 4)", "(-10, 40, 5)");
    compare("another camera's, shown to all", sceneText(cameraText("Camera", "", "") + other), "/World/Other");
    // Where the image's corners are, by the image alone.
    expectQuarters("a plate fills the frame", render(plateScene()), kTopLeft, kTopRight, kBottomLeft, kBottomRight);
    expectQuarters("turned a half about z", render(plateScene("        float3 backPlate:plate:rotateXYZ:tweak = (0, 0, 180)\n")),
                   kBottomRight, kBottomLeft, kTopRight, kTopLeft);
    // Seen from behind it is the other way round.
    expectQuarters("turned a half about y", render(plateScene("        float3 backPlate:plate:rotateXYZ:tweak = (0, 180, 0)\n")),
                   kTopRight, kTopLeft, kBottomRight, kBottomLeft);
}

void shown()
{
    const Color black = {0.0, 0.0, 0.0};
    expect("a camera without a plate", render(sceneText(cameraText("Camera", "", ""))).mean(), black, 0.0);
    expect("plates off (ucr:backPlates)", render(plateScene(), {{"ucr:backPlates", VtValue(false)}}).mean(), black, 0.0);
    expect("a muted plate", render(plateScene("        token backPlate:plate:plateVisibility = \"mute\"\n")).mean(), black,
           0.0);
    expectQuarters("a plate shown to all", render(plateScene("        token backPlate:plate:plateVisibility = \"all\"\n")),
                   kTopLeft, kTopRight, kBottomLeft, kBottomRight);
    // Another camera's own plate is not for this one.
    const std::string other = cameraText("Other", kPlate, image(kQuarters) + "        float focusDistance = 6\n", "(4, 2.5, 4)",
                                         "(-10, 40, 5)");
    expect("another camera's own plate", render(sceneText(cameraText("Camera", "", "") + other)).mean(), black, 0.0);
    // A focus distance of 0, which is what a camera has that says none, is a plate of no size.
    expect("a focus distance of 0", render(plateScene("        float focusDistance = 0\n")).mean(), black, 0.0);
    // UsdGeom: a plate whose image cannot be read is black.
    expect("an image that is not there",
           render(sceneText(cameraText("Camera", kPlate, image("back_plate_test_none.hdr")))).mean(), black, 1.0);
    expect("no image", render(sceneText(cameraText("Camera", kPlate, ""))).mean(), black, 1.0);
}

void values()
{
    const std::string grey = "back_plate_test_grey.hdr";
    writeHdr(grey, 4, 4, [](int, int) { return Color{0.5, 0.5, 0.5}; });
    const auto plate = [&](const std::string& file, const std::string& attributes) {
        return sceneText(cameraText("Camera", kPlate, image(file) + attributes));
    };
    // (value * slope + offset) ^ power, each channel by itself.
    expect("graded", render(plate(grey, "        float3 backPlate:plate:luma:slope = (0.5, 1, 2)\n"
                                        "        float3 backPlate:plate:luma:offset = (0.1, 0, 0)\n"
                                        "        float3 backPlate:plate:luma:power = (2, 1, 0.5)\n"))
                         .mean(),
           {0.1225, 0.5, 1.0}, 1.0);
    expect("graded below black", render(plate(grey, "        float3 backPlate:plate:luma:offset = (-1, -0.5, 0)\n")).mean(),
           {0.0, 0.0, 0.5}, 1.0);
    // The camera's exposure is for the light of the scene. A plate is an image already.
    expect("through a camera two stops up", render(plate(grey, "        float exposure = 2\n")).mean(), {0.5, 0.5, 0.5}, 1.0);
    // An image of 8 bits is sRGB, as a texture's is: 128 of 255 is 0.2158.
    writePng("back_plate_test_srgb.png", 4, 4, 3, [](int, int, int c) { return c == 0 ? 128 : c == 1 ? 255 : 0; });
    expect("an image of 8 bits", render(plate("back_plate_test_srgb.png", "")).mean(), {0.2158, 1.0, 0.0}, 1.0);
    // The image in the rendering colour space: Rec.709's red in ACEScg.
    writeHdr("back_plate_test_red.hdr", 4, 4, [](int, int) { return Color{1.0, 0.0, 0.0}; });
    expect("rendered in ACEScg",
           render(plate("back_plate_test_red.hdr", ""), {{"ucr:renderingColorSpace", VtValue(std::string("acescg"))}}).mean(),
           {0.6131, 0.0702, 0.0206}, 1.0);
    // Lines of one texel, black and of 2 in turn, 512 of them across 64 pixels: each pixel has their mean.
    writeHdr("back_plate_test_lines.hdr", 512, 8, [](int col, int) { return col % 2 ? Color{2.0, 2.0, 2.0} : Color{0.0, 0.0, 0.0}; });
    const Image lines = render(plate("back_plate_test_lines.hdr", ""));
    double furthest = 0.0;
    for (int y = 0; !lines.empty() && y < kHeight; ++y)
        for (int x = 0; x < kWidth; ++x)
            furthest = std::max(furthest, std::fabs(double(lines.at(x, y)[0]) - 1.0));
    check(!lines.empty() && furthest < 0.1,
          TfStringPrintf("%-52s no pixel further than %.3f from their mean", "an image finer than the frame", furthest));

    // alpha:image: its one channel, the second of two, the fourth of four. Three are no alpha. Its left half
    // is clear here and its right half a half (128 of 255).
    const double half = 128.0 / 255.0;
    const Color dim = {0.5 * half, 0.5 * half, 0.5 * half};
    for (int channels = 1; channels <= 4; ++channels)
    {
        const std::string file = TfStringPrintf("back_plate_test_alpha%d.png", channels);
        writePng(file, 4, 4, channels, [&](int col, int, int c) { return c == channels - 1 ? (col < 2 ? 0 : 128) : 255; });
        const Image image = render(plate(grey, "        asset backPlate:plate:alpha:image = @" + file + "@\n"));
        const std::string name = TfStringPrintf("an alpha image of %d channel%s", channels, channels > 1 ? "s" : "");
        if (channels == 3)
            expect(name + ": none", image.mean(), {0.5, 0.5, 0.5}, 1.0);
        else
        {
            expect(name + ", its clear half", image.mean(2, 2, 24, 46), {0.0, 0.0, 0.0}, 0.0);
            expect(name + ", its other half", image.mean(40, 2, 62, 46), dim, half);
        }
    }
}

void withAScene()
{
    const auto camera = [](const std::string& attributes, const std::string& schemas = kPlate) {
        return cameraText("Camera", schemas, attributes, "(0, 0, 0)", "(0, 0, 0)");
    };
    const Color black = {0.0, 0.0, 0.0};
    // A square in the middle of the view, nearer than the plate and further: it is in front of the plate
    // either way, as it is without one. There is no light but the one a scene without lights has.
    for (const bool beyond : {false, true})
    {
        const std::string square1 = square("Square", beyond ? 2.0 : 0.5, beyond ? -20.0 : -5.0);
        const std::string name = beyond ? "a square beyond the plate" : "a square before the plate";
        const Image bare = render(sceneText(camera("", "") + square1));
        const Image plated = render(sceneText(camera(image(kQuarters)) + square1));
        const std::array<double, 4> middle = bare.mean(24, 16, 40, 32);
        expect(name + ", without a plate", middle, {middle[0], middle[1], middle[2]}, 1.0);
        expect(name + ", without a plate, beside it", bare.mean(0, 0, 12, 48), black, 0.0);
        expect(name + ": the square", plated.mean(24, 16, 40, 32), {middle[0], middle[1], middle[2]}, 1.0);
        expect(name + ": the plate beside it, top", plated.mean(3, 30, 12, 45), kTopLeft, 1.0);
        expect(name + ": the plate beside it, bottom", plated.mean(52, 3, 61, 18), kBottomRight, 1.0);
    }

    // A camera that shows a plate shows no dome, also where the plate is not.
    const std::string dome = "    def DomeLight \"Dome\"\n    {\n        float inputs:intensity = 0.25\n    }\n";
    expect("a dome, without a plate", render(sceneText(camera("", "") + dome)).mean(), {0.25, 0.25, 0.25}, 1.0);
    expectQuarters("a dome and a plate", render(sceneText(camera(image(kQuarters)) + dome)), kTopLeft, kTopRight, kBottomLeft,
                   kBottomRight);
    const Image small =
        render(sceneText(camera(image(kQuarters) + "        float2 backPlate:plate:scale:tweak = (0.5, 0.5)\n") + dome));
    expect("a dome and a small plate: the plate", small.mean(19, 27, 29, 33), kTopLeft, 1.0);
    expect("a dome and a small plate: beside it", small.mean(0, 0, 12, 48), black, 0.0);
    expect("a dome and a plate, plates off",
           render(sceneText(camera(image(kQuarters)) + dome), {{"ucr:backPlates", VtValue(false)}}).mean(),
           {0.25, 0.25, 0.25}, 1.0);
    // The dome lights the scene all the same: a square in it is as bright with the plate as without.
    const std::string lit = square("Square", 0.5, -5.0);
    const std::array<double, 4> without =
        render(sceneText(camera("", "") + dome + lit), {{"domeLightCameraVisibility", VtValue(false)}}).mean(24, 16, 40, 32);
    expect("a dome, a plate and a square: the square", render(sceneText(camera(image(kQuarters)) + dome + lit)).mean(24, 16, 40, 32),
           {without[0], without[1], without[2]}, 1.0, 0.03);
    check(without[0] > 0.01, TfStringPrintf("%-52s %.3f", "the dome lights the square", without[0]));

    // Two plates: a small one that is half clear, nearer than one that fills the frame.
    writeHdr("back_plate_test_grey.hdr", 4, 4, [](int, int) { return Color{0.5, 0.5, 0.5}; });
    writePng("back_plate_test_half.png", 4, 4, 1, [](int, int, int) { return 128; });
    const double half = 128.0 / 255.0;
    const Image two = render(sceneText(camera(
        image(kQuarters, "far") + "        float3 backPlate:far:translate:tweak = (0, 0, -10)\n"
                                  "        float2 backPlate:far:scale:tweak = (2, 2)\n" +
            image("back_plate_test_grey.hdr", "near") + "        asset backPlate:near:alpha:image = @back_plate_test_half.png@\n"
                                                        "        float2 backPlate:near:scale:tweak = (0.5, 0.5)\n",
        "\"BackPlateAPI:far\", \"BackPlateAPI:near\"")));
    expect("two plates: the far one alone", two.mean(3, 30, 12, 45), kTopLeft, 1.0);
    expect("two plates: the near one over it", two.mean(19, 29, 27, 34),
           {0.5 * half + (1.0 - half) * kTopLeft[0], 0.5 * half + (1.0 - half) * kTopLeft[1],
            0.5 * half + (1.0 - half) * kTopLeft[2]},
           1.0);
}

void edits()
{
    const std::string grey = "back_plate_test_grey.hdr";
    gEdit = [&](const UsdStageRefPtr& stage) {
        stage->GetPrimAtPath(SdfPath("/World/Camera")).GetAttribute(TfToken("backPlate:plate:image")).Set(SdfAssetPath(grey));
    };
    expect("another image, said later", render(plateScene()).mean(), {0.5, 0.5, 0.5}, 1.0);
    // Of what the stage says already. (What a plate says for the first time once there is an image, and
    // who sees it, UsdImaging's scene indices of 26.11 do not pass on.)
    gEdit = [](const UsdStageRefPtr& stage) {
        stage->GetPrimAtPath(SdfPath("/World/Camera")).GetAttribute(TfToken("backPlate:plate:scale:tweak")).Set(GfVec2f(0.5f, 0.5f));
    };
    const Image small = render(plateScene("        float2 backPlate:plate:scale:tweak = (1, 1)\n"));
    expect("another scale, said later: the plate", small.mean(19, 27, 29, 33), kTopLeft, 1.0);
    expect("another scale, said later: beside it", small.mean(0, 0, 12, 48), {0.0, 0.0, 0.0}, 0.0);
    gEdit = [](const UsdStageRefPtr& stage) {
        stage->GetPrimAtPath(SdfPath("/World/Camera")).GetAttribute(TfToken("focusDistance")).Set(4.0f);
    };
    // Moved back by 4, the plate of a focus distance of 4 is half the frame wide; that of 10 was five sevenths.
    const Image nearer = render(plateScene("        float3 backPlate:plate:translate:tweak = (0, 0, -4)\n"));
    expect("another focus distance, said later: the plate", nearer.mean(19, 29, 27, 34), kTopLeft, 1.0);
    expect("another focus distance, said later: beside it", nearer.mean(10, 2, 15, 46), {0.0, 0.0, 0.0}, 0.0);
    // The camera moves on: the plate goes with it.
    gEdit = [](const UsdStageRefPtr& stage) {
        stage->GetPrimAtPath(SdfPath("/World/Camera")).GetAttribute(TfToken("xformOp:translate")).Set(GfVec3d(-7.0, 1.0, 3.0));
    };
    expectQuarters("the camera moved later", render(plateScene()), kTopLeft, kTopRight, kBottomLeft, kBottomRight);
}

}  // namespace

int main()
{
    writeHdr(kQuarters, 8, 6, [](int col, int row) { return quarter((col + 0.5) / 8.0, 1.0 - (row + 0.5) / 6.0); });
    geometry();
    shown();
    values();
    withAScene();
    edits();
    std::printf(failures ? "%d failed\n" : "all passed\n", failures);
    return failures ? 1 : 0;
}

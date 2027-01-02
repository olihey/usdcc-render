// Renders a white Lambertian plane lit by one UsdLux light at a time, direct lighting only, and
// checks the radiance the camera sees straight down at the point under the light against the
// irradiance computed by hand: Lo = E / pi. Next event estimation and BSDF rays that hit the
// light both contribute (weighted by MIS), so wrong pdfs or weights show up as a wrong mean.
#include "engine.h"

#include <pxr/base/gf/half.h>
#include <pxr/base/gf/vec3d.h>
#include <pxr/base/gf/vec3f.h>
#include <pxr/base/gf/vec4d.h>
#include <pxr/base/tf/token.h>
#include <pxr/base/vt/array.h>
#include <pxr/imaging/hd/renderBuffer.h>
#include <pxr/imaging/hd/tokens.h>
#include <pxr/usd/sdf/assetPath.h>
#include <pxr/usd/sdf/layer.h>
#include <pxr/usd/sdf/types.h>
#include <pxr/usd/usd/attribute.h>
#include <pxr/usd/usd/prim.h>
#include <pxr/usd/usd/relationship.h>
#include <pxr/usd/usd/stage.h>
#include <pxr/usdImaging/usdImagingGL/engine.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <vector>
#include <string>

PXR_NAMESPACE_USING_DIRECTIVE

namespace {

int failures = 0;
constexpr double kPi = 3.14159265358979323846;
constexpr double kHeight = 2.0;  // of every light above the plane
int gFocalLength = 2000;         // of the next render's camera, which sees a square of 0.2 with it
bool gRough = false;             // the plane is rough enough to leave lamps to next event estimation alone
bool gShutter = false;           // the next render's camera has its shutter open around frame 1
std::string gColorSpace;         // ucr:renderingColorSpace for the next render; empty: linear Rec.709
int gChannel = 0;                // of the image, that the next render gives the mean of

// The scene: a white plane at y = 0 with a Lambertian OpenPBR surface, a camera far above
// looking down at the origin through a narrow field of view, and the light under test.
std::string sceneText(const std::string& light)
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
        float focalLength = )" + std::to_string(gFocalLength) + R"(
        float2 clippingRange = (1, 100)
)" + (gShutter ? "        double shutter:open = -0.5\n        double shutter:close = 0.5\n" : "") + R"(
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
)" + (gRough ? "            float inputs:specular_roughness = 0.8\n" : "") + R"(            token outputs:out
        }
    }
)" + light + "\n}\n";
}

// The mean value of the colour AOV's red, or of gChannel, once converged.
bool gGuiding = false;  // ucr:pathGuiding for the next render
// Done to the next render's stage once it has an image: the value is that of the image after it.
std::function<void(const UsdStageRefPtr&)> gEdit;

double render(const std::string& light, const std::string& name)
{
    SdfLayerRefPtr layer = SdfLayer::CreateAnonymous(".usda");
    layer->ImportFromString(sceneText(light));
    if (const char* dump = std::getenv("UCR_LIGHT_TEST_DUMP"))  // for looking at a case
        if (name == dump)
            std::ofstream(name + ".usda") << sceneText(light);
    UsdStageRefPtr stage = UsdStage::Open(layer);

    UsdImagingGLEngine engine{ucrEngineParameters()};
    if (!engine.SetRendererPlugin(TfToken("HdUcrRendererPlugin")))
    {
        std::printf("FAIL %s: renderer does not load\n", name.c_str());
        ++failures;
        return -1.0;
    }
    engine.SetEnablePresentation(false);
    engine.SetRendererSetting(TfToken("ucr:maxSamples"), VtValue(2048));
    engine.SetRendererSetting(TfToken("ucr:noiseThreshold"), VtValue(0.0f));
    engine.SetRendererSetting(TfToken("ucr:maxBounces"), VtValue(1));
    engine.SetRendererSetting(TfToken("ucr:pathGuiding"), VtValue(gGuiding));
    if (!gColorSpace.empty())
        engine.SetRendererSetting(TfToken("ucr:renderingColorSpace"), VtValue(gColorSpace));
    engine.SetCameraPath(SdfPath("/World/Camera"));
    engine.SetRenderViewport(GfVec4d(0, 0, 32, 32));
    UsdImagingGLRenderParams params;
    if (gShutter)
        params.frame = UsdTimeCode(1.0);
    for (int image = 0; image < (gEdit ? 2 : 1); ++image)
    {
        if (image == 1)
            gEdit(stage);
        const auto start = std::chrono::steady_clock::now();
        while (std::chrono::steady_clock::now() - start < std::chrono::seconds(60))
        {
            engine.Render(stage->GetPseudoRoot(), params);
            if (engine.IsConverged())
                break;
        }
    }
    HdRenderBuffer* buffer = engine.GetAovRenderBuffer(HdAovTokens->color);
    if (!buffer)
        return -1.0;
    buffer->Resolve();
    const void* data = buffer->Map();
    const size_t count = size_t(buffer->GetWidth()) * buffer->GetHeight();
    double sum = 0.0;
    for (size_t i = 0; i < count; ++i)
    {
        if (buffer->GetFormat() == HdFormatFloat16Vec4)
            sum += double(static_cast<const GfHalf*>(data)[i * 4 + gChannel]);
        else if (buffer->GetFormat() == HdFormatFloat32Vec4)
            sum += double(static_cast<const float*>(data)[i * 4 + gChannel]);
    }
    buffer->Unmap();
    return count ? sum / double(count) : -1.0;
}

void expect(const std::string& name, const std::string& light, double irradiance, double tolerance = 0.02)
{
    const double expected = irradiance / kPi;
    const double got = render(light, name);
    const double error = std::fabs(got - expected) / std::max(expected, 1e-6);
    const bool ok = expected > 1e-6 ? error <= tolerance : std::fabs(got) <= 1e-3;
    std::printf("%s %-28s expected %.5f, got %.5f (%+.2f%%)\n", ok ? "ok  " : "FAIL", name.c_str(),
                expected, got, expected > 1e-6 ? 100.0 * (got - expected) / expected : 0.0);
    if (!ok)
        ++failures;
}

// A colour, and what a matrix makes of it.
struct Rgb
{
    double v[3];
};
Rgb times(const double m[3][3], const Rgb& c)
{
    Rgb out;
    for (int row = 0; row < 3; ++row)
        out.v[row] = m[row][0] * c.v[0] + m[row][1] * c.v[1] + m[row][2] * c.v[2];
    return out;
}

// The published matrices between linear Rec.709 and ACEScg (AP1), with the white of each kept.
const double toAp1[3][3] = {{0.6130974, 0.3395231, 0.0473795},
                            {0.0701937, 0.9163539, 0.0134524},
                            {0.0206156, 0.1095698, 0.8698147}};
const double fromAp1[3][3] = {{1.7050510, -0.6217921, -0.0832590},
                              {-0.1302564, 1.1408047, -0.0105483},
                              {-0.0240034, -0.1289690, 1.1529724}};

// Each channel of the image against the irradiance of a light of radiance 1 times a colour, in the
// rendering colour space given.
void expectColor(const std::string& name, const std::string& space, const std::string& light, double irradiance,
                 const Rgb& color)
{
    gColorSpace = space;
    for (gChannel = 0; gChannel < 3; ++gChannel)
        expect(name + (gChannel == 0 ? ", red" : gChannel == 1 ? ", green" : ", blue"), light,
               irradiance * color.v[gChannel]);
    gChannel = 0;
    gColorSpace.clear();
}

// The same with path guiding, whose directions BSDF rays then take part of the time: the
// result must not change.
void expectGuided(const std::string& name, const std::string& light, double irradiance)
{
    gGuiding = true;
    expect(name + ", guided", light, irradiance);
    gGuiding = false;
}

// And with the plane so rough that its rays do not look for the lamps they pass (ucr_lamps_sampled_alone): next
// event estimation has all of their light then, but not that of meshes, domes and distant lights.
void expectRough(const std::string& name, const std::string& light, double irradiance, double tolerance = 0.02)
{
    gRough = true;
    expect(name + ", rough", light, irradiance, tolerance);
    gRough = false;
}

// A light at (0, kHeight, 0) facing down (its -Z along -Y), with the given type and inputs.
std::string downLight(const std::string& type, const std::string& inputs)
{
    return "    def " + type + " \"Light\"\n    {\n" + inputs +
           "        double3 xformOp:translate = (0, " + std::to_string(kHeight) +
           ", 0)\n        float xformOp:rotateX = -90\n"
           "        uniform token[] xformOpOrder = [\"xformOp:translate\", \"xformOp:rotateX\"]\n    }";
}

// The form factor from a point to a parallel rectangle [0, x] x [0, y] above it at distance 1,
// the point under its corner.
double cornerFormFactor(double x, double y)
{
    const double a = std::sqrt(1.0 + x * x), b = std::sqrt(1.0 + y * y);
    return (x / a * std::atan(y / a) + y / b * std::atan(x / b)) / (2.0 * kPi);
}

// Irradiance under the centre of a w x h rectangle of radiance L, parallel at distance H: four
// times the form factor from a point under a corner of a (w/2) x (h/2) rectangle.
double rectIrradiance(double L, double w, double h, double H)
{
    return 4.0 * kPi * L * cornerFormFactor(0.5 * w / H, 0.5 * h / H);
}

// Irradiance at the origin (normal +Y) from the side of a cylinder of radiance L along X at
// height H, by quadrature.
double cylinderIrradiance(double L, double radius, double length, double H)
{
    const int nx = 800, np = 800;
    double sum = 0.0;
    for (int i = 0; i < nx; ++i)
        for (int j = 0; j < np; ++j)
        {
            const double x = (-0.5 + (i + 0.5) / nx) * length;
            const double phi = 2.0 * kPi * (j + 0.5) / np;
            const double ny = std::cos(phi), nz = std::sin(phi);
            const double px = x, py = H + radius * ny, pz = radius * nz;  // point on the side
            const double d2 = px * px + py * py + pz * pz, d = std::sqrt(d2);
            const double cosSurface = py / d;                           // at the origin, normal +Y
            const double cosLight = -(ny * py + nz * pz) / d;            // towards the origin
            if (cosSurface > 0.0 && cosLight > 0.0)
                sum += L * cosSurface * cosLight / d2;
        }
    const double dA = (length / nx) * (2.0 * kPi * radius / np);
    return sum * dA;
}

// A lat-long environment for the dome test, as a Radiance .hdr: the upper half sky of radiance
// kSky, the lower half black, and a patch of kSun over the given texels (rows from the top).
constexpr int kEnvWidth = 512, kEnvHeight = 256;
constexpr double kSky = 0.5, kSun = 2000.0;
constexpr int kSunCol0 = 120, kSunCol1 = 128, kSunRow0 = 60, kSunRow1 = 68;

void writeEnvironment(const std::string& path)
{
    std::ofstream out(path, std::ios::binary);
    out << "#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y " << kEnvHeight << " +X " << kEnvWidth << "\n";
    for (int row = 0; row < kEnvHeight; ++row)
        for (int col = 0; col < kEnvWidth; ++col)
        {
            double v = row < kEnvHeight / 2 ? kSky : 0.0;
            if (row >= kSunRow0 && row < kSunRow1 && col >= kSunCol0 && col < kSunCol1)
                v = kSun;
            unsigned char rgbe[4] = {0, 0, 0, 0};
            if (v > 1e-32)
            {
                int e;
                const double m = std::frexp(v, &e) * 256.0 / v;
                rgbe[0] = rgbe[1] = rgbe[2] = (unsigned char)(v * m);
                rgbe[3] = (unsigned char)(e + 128);
            }
            out.write(reinterpret_cast<const char*>(rgbe), 4);
        }
}

// A texture for a rect light, as a Radiance .hdr of 256 x 256 texels: value(left, top) says what the
// texels of each quarter are, by whether they are in the image's left half and in its top half.
template <typename Value>
void writeQuarters(const std::string& path, Value&& value)
{
    const int size = 256;
    std::ofstream out(path, std::ios::binary);
    out << "#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y " << size << " +X " << size << "\n";
    for (int row = 0; row < size; ++row)
        for (int col = 0; col < size; ++col)
        {
            const double v = value(col < size / 2, row < size / 2);
            unsigned char rgbe[4] = {0, 0, 0, 0};
            if (v > 1e-32)
            {
                int e;
                const double m = std::frexp(v, &e) * 256.0 / v;
                rgbe[0] = rgbe[1] = rgbe[2] = (unsigned char)(v * m);
                rgbe[3] = (unsigned char)(e + 128);
            }
            out.write(reinterpret_cast<const char*>(rgbe), 4);
        }
}

// A texture of one colour, as a Radiance .hdr of 64 x 32 texels. The colour's parts are eighths of
// its largest or so, which the format has exactly.
void writeColor(const std::string& path, const Rgb& color)
{
    const int width = 64, height = 32;
    int e;
    const double largest = std::max(color.v[0], std::max(color.v[1], color.v[2]));
    const double scale = std::frexp(largest, &e) * 256.0 / largest;
    const unsigned char rgbe[4] = {(unsigned char)(color.v[0] * scale), (unsigned char)(color.v[1] * scale),
                                   (unsigned char)(color.v[2] * scale), (unsigned char)(e + 128)};
    std::ofstream out(path, std::ios::binary);
    out << "#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y " << height << " +X " << width << "\n";
    for (int i = 0; i < width * height; ++i)
        out.write(reinterpret_cast<const char*>(rgbe), 4);
}

// The direction whose light a point of a dome's image shows, in the dome's frame, by the image's
// format (UsdLux's texture:format): x across from the left and y down from the top, both from 0 to 1.
// False where the image shows nothing. A lat-long is OpenEXR's: +Y up, +Z in the middle, +X a
// quarter to its left. In the others +Z is in the middle as well, +X to its right and +Y up: a
// mirrored ball as a camera on +Z sees it, an angular map with the angle from +Z as the radius, and
// a cube unfolded round its +Z face, with +Y above it, -Y below it and -Z below that.
bool domeDirection(const std::string& format, double x, double y, double d[3])
{
    if (format == "latlong")
    {
        const double longitude = kPi - 2.0 * kPi * x, latitude = (0.5 - y) * kPi;
        d[0] = std::cos(latitude) * std::sin(longitude);
        d[1] = std::sin(latitude);
        d[2] = std::cos(latitude) * std::cos(longitude);
        return true;
    }
    if (format == "cubeMapVerticalCross")
    {
        const int col = std::min(int(3.0 * x), 2), row = std::min(int(4.0 * y), 3);
        const double u = 2.0 * (3.0 * x - col) - 1.0, v = 1.0 - 2.0 * (4.0 * y - row);
        if (col != 1 && row != 1)
            return false;
        if (row == 0)
            d[0] = u, d[1] = 1.0, d[2] = -v;
        else if (row == 2)
            d[0] = u, d[1] = -1.0, d[2] = v;
        else if (row == 3)
            d[0] = u, d[1] = -v, d[2] = -1.0;
        else if (col == 0)
            d[0] = -1.0, d[1] = v, d[2] = u;
        else if (col == 1)
            d[0] = u, d[1] = v, d[2] = 1.0;
        else
            d[0] = 1.0, d[1] = v, d[2] = -u;
        const double length = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
        for (int c = 0; c < 3; ++c)
            d[c] /= length;
        return true;
    }
    const double u = 2.0 * x - 1.0, v = 1.0 - 2.0 * y, r = std::sqrt(u * u + v * v);
    if (r > 1.0)
        return false;
    if (format == "angular")
    {
        const double phi = kPi * r, across = r > 0.0 ? std::sin(phi) / r : 0.0;
        d[0] = across * u;
        d[1] = across * v;
        d[2] = std::cos(phi);
        return true;
    }
    // The mirrored ball: its normal there reflects the camera's ray, which goes along -Z.
    const double nz = std::sqrt(1.0 - r * r);
    d[0] = 2.0 * nz * u;
    d[1] = 2.0 * nz * v;
    d[2] = 2.0 * nz * nz - 1.0;
    return true;
}

// A dome's image in a format, as a Radiance .hdr: each texel is the mean of sky(direction) over it.
template <typename Sky>
void writeDome(const std::string& path, const std::string& format, Sky&& sky)
{
    const int width = format == "cubeMapVerticalCross" ? 384 : 512;
    const int height = format == "latlong" ? 256 : 512;
    const int fine = 4;
    std::ofstream out(path, std::ios::binary);
    out << "#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y " << height << " +X " << width << "\n";
    for (int row = 0; row < height; ++row)
        for (int col = 0; col < width; ++col)
        {
            double v = 0.0;
            for (int j = 0; j < fine; ++j)
                for (int i = 0; i < fine; ++i)
                {
                    double d[3];
                    if (domeDirection(format, (col + (i + 0.5) / fine) / width, (row + (j + 0.5) / fine) / height, d))
                        v += sky(d) / (fine * fine);
                }
            unsigned char rgbe[4] = {0, 0, 0, 0};
            if (v > 1e-32)
            {
                int e;
                const double m = std::frexp(v, &e) * 256.0 / v;
                rgbe[0] = rgbe[1] = rgbe[2] = (unsigned char)(v * m);
                rgbe[3] = (unsigned char)(e + 128);
            }
            out.write(reinterpret_cast<const char*>(rgbe), 4);
        }
}

// The irradiance at the origin from a line light along X whose middle is at (along, H, z): the radiant
// intensity of each unit of its length is K seen from its side, and K times the sine of the angle from its
// axis elsewhere, as the side of a thin cylinder has it.
double lineIrradiance(double K, double length, double H, double z = 0.0, double along = 0.0)
{
    const int n = 20000;
    double sum = 0.0;
    for (int i = 0; i < n; ++i)
    {
        const double x = along + (-0.5 + (i + 0.5) / n) * length;
        const double side2 = H * H + z * z, d2 = x * x + side2, d = std::sqrt(d2);
        sum += K * (std::sqrt(side2) / d) * (H / d) / d2;
    }
    return sum * length / n;
}

// A sphere light that is to be treated as a point and a cylinder light that is to be treated as a line
// (UsdLux's treatAsPoint and treatAsLine): they are what a radius of 0 makes of them, whatever their radius
// and whether they are normalized. The point's intensity is its radiant intensity, and the line's that of
// all its length seen from its side. A small thing in the way hides all of them.
void pointsAndLines()
{
    const double H = kHeight;
    const auto at = [](const std::string& type, const std::string& inputs, double x, double z) {
        return "    def " + type + " \"Light\"\n    {\n" + inputs + "        double3 xformOp:translate = (" +
               std::to_string(x) + ", " + std::to_string(kHeight) + ", " + std::to_string(z) +
               ")\n        uniform token[] xformOpOrder = [\"xformOp:translate\"]\n    }";
    };
    const std::string asPoint = "        bool treatAsPoint = 1\n", asLine = "        bool treatAsLine = 1\n";
    const std::string normalized = "        bool inputs:normalize = 1\n";

    // A sphere of radius 0.3 to the left.
    const std::string ball = "        float inputs:radius = 0.3\n";
    const double d2 = 4.0 + H * H, cosine = H / std::sqrt(d2);
    const double sphere = kPi * 0.09 * cosine / d2, point = cosine / d2;
    expect("sphere to the left", at("SphereLight", ball, -2.0, 0.0), sphere);
    expect("treat as point", at("SphereLight", ball + asPoint, -2.0, 0.0), point);
    expectRough("treat as point", at("SphereLight", ball + asPoint, -2.0, 0.0), point);
    expect("treat as point, off", at("SphereLight", ball + "        bool treatAsPoint = 0\n", -2.0, 0.0), sphere);
    expect("treat as point, intensity 3", at("SphereLight", ball + asPoint + "        float inputs:intensity = 3\n", -2.0, 0.0),
           3.0 * point);
    expect("treat as point, normalized", at("SphereLight", ball + normalized + asPoint, -2.0, 0.0), point);
    expect("treat as point, radius 0.1", at("SphereLight", "        float inputs:radius = 0.1\n" + asPoint, -2.0, 0.0), point);
    expect("treat as point, radius 0", at("SphereLight", "        float inputs:radius = 0\n" + asPoint, -2.0, 0.0), point);
    // A small square a quarter of the way to the plane: it hides a little of the sphere and all of the point.
    const std::string speck =
        "\n    def Mesh \"Blocker\"\n    {\n"
        "        int[] faceVertexCounts = [4]\n        int[] faceVertexIndices = [0, 1, 2, 3]\n"
        "        point3f[] points = [(-1.55, 1.5, -0.05), (-1.45, 1.5, -0.05), (-1.45, 1.5, 0.05), (-1.55, 1.5, 0.05)]\n"
        "        uniform bool doubleSided = 1\n    }";
    const double dimmed = render(at("SphereLight", ball, -2.0, 0.0) + speck, "sphere behind a speck") * kPi / sphere;
    std::printf("%s sphere behind a speck: %.3f of it arrives\n", dimmed > 0.8 && dimmed < 0.99 ? "ok  " : "FAIL", dimmed);
    failures += dimmed > 0.8 && dimmed < 0.99 ? 0 : 1;
    expect("treat as point, behind a speck", at("SphereLight", ball + asPoint, -2.0, 0.0) + speck, 0.0);
    // Said once there is an image. UsdImaging tells of a light's inputs alone, so one of them is said with it.
    gEdit = [](const UsdStageRefPtr& stage) {
        UsdPrim light = stage->GetPrimAtPath(SdfPath("/World/Light"));
        light.GetAttribute(TfToken("treatAsPoint")).Set(true);
        light.GetAttribute(TfToken("inputs:intensity")).Set(2.0f);
    };
    expect("treat as point, said later", at("SphereLight", ball + "        float inputs:intensity = 1\n", -2.0, 0.0),
           2.0 * point);
    gEdit = nullptr;

    // A cylinder of radius 0.1 and length 2 behind the origin. It sends about what a line with its radiance
    // times the width it shows would, and a little more: its near side is nearer than its axis, by which
    // its ends are further apart as the plane sees them.
    const std::string tube = "        float inputs:radius = 0.1\n        float inputs:length = 2\n";
    const double thin = lineIrradiance(0.2, 2.0, H, -2.0), line = lineIrradiance(0.5, 2.0, H, -2.0);
    const double cylinder = render(at("CylinderLight", tube, 0.0, -2.0), "cylinder behind") * kPi;
    std::printf("%s cylinder behind: %.3f of a line as wide\n", cylinder > thin && cylinder < 1.05 * thin ? "ok  " : "FAIL",
                cylinder / thin);
    failures += cylinder > thin && cylinder < 1.05 * thin ? 0 : 1;
    expect("treat as line", at("CylinderLight", tube + asLine, 0.0, -2.0), line);
    expectRough("treat as line", at("CylinderLight", tube + asLine, 0.0, -2.0), line);
    expect("treat as line, off", at("CylinderLight", tube + "        bool treatAsLine = 0\n", 0.0, -2.0), cylinder);
    expect("treat as line, intensity 3", at("CylinderLight", tube + asLine + "        float inputs:intensity = 3\n", 0.0, -2.0),
           3.0 * line);
    // Seen from near its end, and from right below.
    expect("treat as line, to the side", at("CylinderLight", tube + asLine, 3.0, -2.0), lineIrradiance(0.5, 2.0, H, -2.0, 3.0));
    expect("treat as line, above", at("CylinderLight", tube + asLine, 0.0, 0.0), lineIrradiance(0.5, 2.0, H));
    // A long one that is nearer, its end above the plane's middle.
    expect("treat as line, long and near",
           "    def CylinderLight \"Light\"\n    {\n        float inputs:radius = 0.01\n        float inputs:length = 8\n" +
               asLine + "        double3 xformOp:translate = (4, 1, 0)\n"
                        "        uniform token[] xformOpOrder = [\"xformOp:translate\"]\n    }",
           lineIrradiance(1.0 / 8.0, 8.0, 1.0, 0.0, 4.0));
    expect("treat as line, normalized", at("CylinderLight", tube + normalized + asLine, 0.0, -2.0), line);
    expect("treat as line, radius 0.02",
           at("CylinderLight", "        float inputs:radius = 0.02\n        float inputs:length = 2\n" + asLine, 0.0, -2.0), line);
    const std::string thread = "        float inputs:radius = 0\n        float inputs:length = 2\n";
    expect("cylinder, radius 0", at("CylinderLight", thread, 0.0, -2.0), line);
    expect("treat as line, radius 0", at("CylinderLight", thread + asLine, 0.0, -2.0), line);
    // A strip along it, a quarter of the way to the plane: it hides a part of the cylinder and all of the line.
    const std::string strip =
        "\n    def Mesh \"Blocker\"\n    {\n"
        "        int[] faceVertexCounts = [4]\n        int[] faceVertexIndices = [0, 1, 2, 3]\n"
        "        point3f[] points = [(-1.5, 1.5, -1.55), (1.5, 1.5, -1.55), (1.5, 1.5, -1.45), (-1.5, 1.5, -1.45)]\n"
        "        uniform bool doubleSided = 1\n    }";
    const double left = render(at("CylinderLight", tube, 0.0, -2.0) + strip, "cylinder behind a strip") * kPi / cylinder;
    std::printf("%s cylinder behind a strip: %.3f of it arrives\n", left > 0.2 && left < 0.8 ? "ok  " : "FAIL", left);
    failures += left > 0.2 && left < 0.8 ? 0 : 1;
    expect("treat as line, behind a strip", at("CylinderLight", tube + asLine, 0.0, -2.0) + strip, 0.0);
    gEdit = [](const UsdStageRefPtr& stage) {
        UsdPrim light = stage->GetPrimAtPath(SdfPath("/World/Light"));
        light.GetAttribute(TfToken("treatAsLine")).Set(true);
        light.GetAttribute(TfToken("inputs:intensity")).Set(2.0f);
    };
    expect("treat as line, said later", at("CylinderLight", tube + "        float inputs:intensity = 1\n", 0.0, -2.0), 2.0 * line);
    gEdit = nullptr;
    // A line and a sphere together: the light tree takes each by what it sends.
    expect("treat as line, and a sphere",
           at("CylinderLight", tube + asLine, 0.0, -2.0) + "\n" +
               "    def SphereLight \"Ball\"\n    {\n        float inputs:radius = 0.3\n"
               "        double3 xformOp:translate = (-2, " + std::to_string(H) + ", 0)\n"
               "        uniform token[] xformOpOrder = [\"xformOp:translate\"]\n    }",
           line + sphere);
}

// The formats of a dome's image (UsdLux's texture:format) and the pole axis of DomeLight_1.
void domeFormats()
{
    const auto dome = [](const std::string& type, const std::string& file, const std::string& inputs) {
        return "    def " + type + " \"Light\"\n    {\n        asset inputs:texture:file = @" + file + "@\n" + inputs +
               "    }";
    };
    const auto as = [](const std::string& format) { return "        token inputs:texture:format = \"" + format + "\"\n"; };
    const auto turned = [](const std::string& axis, int degrees) {
        return "        float xformOp:rotate" + axis + " = " + std::to_string(degrees) +
               "\n        uniform token[] xformOpOrder = [\"xformOp:rotate" + axis + "\"]\n";
    };
    // Skies of radiance 1 on the side of an axis, which give pi once that axis is up; one within 60
    // degrees of +Y; and a dim one with a bright disc of 10 degrees round a direction that is not on an axis.
    const double s = std::sqrt(0.5 * 0.5 + 0.7 * 0.7 + 0.5 * 0.5), sun[3] = {0.5 / s, 0.7 / s, 0.5 / s};
    const double dim = 0.2, bright = 50.0, disc = std::sin(10.0 * kPi / 180.0);
    const auto sunny = [&](const double d[3]) {
        const bool in = d[0] * sun[0] + d[1] * sun[1] + d[2] * sun[2] > std::cos(10.0 * kPi / 180.0);
        return in ? bright : d[1] > 0.0 ? dim : 0.0;
    };
    for (const char* kind : {"latlong", "angular", "mirroredBall", "cubeMapVerticalCross"})
    {
        const std::string format = kind;
        const std::string file = "light_test_dome_" + format;
        const std::string name = "dome, " + format;
        writeDome(file + "_y.hdr", format, [](const double d[3]) { return d[1] > 0.0 ? 1.0 : 0.0; });
        writeDome(file + "_x.hdr", format, [](const double d[3]) { return d[0] > 0.0 ? 1.0 : 0.0; });
        writeDome(file + "_z.hdr", format, [](const double d[3]) { return d[2] > 0.0 ? 1.0 : 0.0; });
        writeDome(file + "_cap.hdr", format, [](const double d[3]) { return d[1] > 0.5 ? 1.0 : 0.0; });
        writeDome(file + "_sun.hdr", format, sunny);
        expect(name + ", +Y lit", dome("DomeLight", file + "_y.hdr", as(format)), kPi);
        expect(name + ", +X lit, turned up", dome("DomeLight", file + "_x.hdr", as(format) + turned("Z", 90)), kPi);
        expect(name + ", +X lit, turned down", dome("DomeLight", file + "_x.hdr", as(format) + turned("Z", -90)), 0.0);
        expect(name + ", +Z lit, turned up", dome("DomeLight", file + "_z.hdr", as(format) + turned("X", -90)), kPi);
        expect(name + ", +Z lit, turned down", dome("DomeLight", file + "_z.hdr", as(format) + turned("X", 90)), 0.0);
        expect(name + ", a cap", dome("DomeLight", file + "_cap.hdr", as(format)), 0.75 * kPi);
        expect(name + ", a sun", dome("DomeLight", file + "_sun.hdr", as(format)),
               kPi * dim + (bright - dim) * kPi * disc * disc * sun[1]);
    }
    // One that says no format, or automatic: a cross where the image is 3 wide and 4 high, else a lat-long.
    expect("dome, a cross without a format", dome("DomeLight", "light_test_dome_cubeMapVerticalCross_cap.hdr", ""),
           0.75 * kPi);
    expect("dome, a cross, automatic",
           dome("DomeLight", "light_test_dome_cubeMapVerticalCross_cap.hdr", as("automatic")), 0.75 * kPi);
    expect("dome, a lat-long, automatic", dome("DomeLight", "light_test_dome_latlong_cap.hdr", as("automatic")),
           0.75 * kPi);
    // The format said once there is an image.
    gEdit = [](const UsdStageRefPtr& stage) {
        stage->GetPrimAtPath(SdfPath("/World/Light"))
            .CreateAttribute(TfToken("inputs:texture:format"), SdfValueTypeNames->Token)
            .Set(TfToken("angular"));
    };
    expect("dome, angular said later", dome("DomeLight", "light_test_dome_angular_cap.hdr", as("latlong")), 0.75 * kPi);
    gEdit = nullptr;

    // DomeLight_1: its pole, +Y of the image, is along an axis before the light's own transform turns it.
    // The stage is Y-up, so the scene's axis is +Y.
    const std::string sky = "light_test_dome_latlong_y.hdr";
    const auto pole = [](const std::string& axis) { return "        uniform token poleAxis = \"" + axis + "\"\n"; };
    expect("dome 1, no pole axis", dome("DomeLight_1", sky, ""), kPi);
    expect("dome 1, pole Y", dome("DomeLight_1", sky, pole("Y")), kPi);
    expect("dome 1, pole scene", dome("DomeLight_1", sky, pole("scene")), kPi);
    expect("dome 1, pole Z", dome("DomeLight_1", sky, pole("Z")), 0.5 * kPi);
    // A transform that takes X to Z, Y to X and Z to Y brings the pole up again, if it comes after.
    const std::string cycled = "        matrix4d xformOp:transform = ( (0, 0, 1, 0), (1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 0, 1) )\n"
                               "        uniform token[] xformOpOrder = [\"xformOp:transform\"]\n";
    expect("dome 1, pole Z, turned up", dome("DomeLight_1", sky, pole("Z") + cycled), kPi);
    expect("dome 1, pole Y, turned", dome("DomeLight_1", sky, pole("Y") + cycled), 0.5 * kPi);
    expect("dome 1, angular", dome("DomeLight_1", "light_test_dome_angular_cap.hdr", as("angular")), 0.75 * kPi);
}

// Irradiance of a surface facing +Y from radiance L over latitudes [lat0, lat1] and a span of
// longitude: L * dLon * (sin^2 lat1 - sin^2 lat0) / 2.
double bandIrradiance(double L, double lat0, double lat1, double dLon)
{
    return L * dLon * 0.5 * (std::sin(lat1) * std::sin(lat1) - std::sin(lat0) * std::sin(lat0));
}

void domes()
{
    // A constant one of radiance 1 gives irradiance pi.
    expect("dome, constant", "    def DomeLight \"Light\"\n    {\n    }", kPi);
    expectGuided("dome, constant", "    def DomeLight \"Light\"\n    {\n    }", kPi);
    // A textured one: its sky and a bright patch, both found by the importance map.
    const std::string env = "light_test_env.hdr";
    writeEnvironment(env);
    const auto lat = [](double row) { return kPi / 2.0 - kPi * row / kEnvHeight; };
    const double dLonSun = 2.0 * kPi * (kSunCol1 - kSunCol0) / kEnvWidth;
    const double sun = bandIrradiance(kSun - kSky, lat(kSunRow1), lat(kSunRow0), dLonSun);
    expect("dome, textured", "    def DomeLight \"Light\"\n    {\n        asset inputs:texture:file = @" + env +
                                 "@\n    }",
           kPi * kSky + sun);
    expectGuided("dome, textured", "    def DomeLight \"Light\"\n    {\n        asset inputs:texture:file = @" + env +
                                 "@\n    }",
           kPi * kSky + sun);
    // With a wide distant light 60 degrees from the plane's normal beside it: the two share the light samples
    // by how they face the plane, which a BSDF ray that meets either has to weigh them by as well.
    {
        const double half = 20.0 * kPi / 180.0;
        const double distant = kPi * 4.0 * std::sin(half) * std::sin(half) * 0.5;
        expect("dome, textured, and distant",
               "    def DomeLight \"Light\"\n    {\n        asset inputs:texture:file = @" + env +
                   "@\n    }\n    def DistantLight \"Wide\"\n    {\n        float inputs:angle = 40\n"
                   "        float inputs:intensity = 4\n        float xformOp:rotateX = -30\n"
                   "        uniform token[] xformOpOrder = [\"xformOp:rotateX\"]\n    }",
               kPi * kSky + sun + distant, 0.005);
    }
    // Turned 90 degrees about X, the sky faces the plane's side and the patch moves.
    {
        // Rotating the dome by +90 degrees about X takes its +Y to +Z: half of the sky
        // hemisphere (y > 0 in dome space) is now z > 0 and lights the plane with pi/2 * sky.
        // The patch's direction (dome space) d goes to (d.x, -d.z, d.y); it lights the plane
        // when -d.z > 0, which for longitudes in the patch (cos(lon) < 0) it does.
        const double lon0 = kPi - 2.0 * kPi * kSunCol1 / kEnvWidth;
        const double lon1 = kPi - 2.0 * kPi * kSunCol0 / kEnvWidth;
        // Irradiance on +Y from the patch: integral of L * (-cos(lat) cos(lon)) * cos(lat) dlat dlon.
        const double a0 = lat(kSunRow1), a1 = lat(kSunRow0);
        const double latPart = 0.5 * (a1 - a0) + 0.25 * (std::sin(2.0 * a1) - std::sin(2.0 * a0));
        const double lonPart = -(std::sin(lon1) - std::sin(lon0));
        const double rotatedSun = (kSun - kSky) * latPart * lonPart;
        expect("dome, rotated 90 about X",
               "    def DomeLight \"Light\"\n    {\n        asset inputs:texture:file = @" + env +
                   "@\n        float xformOp:rotateX = 90\n        uniform token[] xformOpOrder = [\"xformOp:rotateX\"]\n    }",
               0.5 * kPi * kSky + rotatedSun);
    }
    domeFormats();
}

}  // namespace

// Usage: light_test [--domes | --points], for the domes alone or the points and lines alone
int main(int argc, char** argv)
{
    if (argc > 1 && std::string(argv[1]) == "--points")
    {
        pointsAndLines();
        std::printf("%s\n", failures ? "points: FAILED" : "points: all passed");
        return failures ? 1 : 0;
    }
    if (argc > 1 && std::string(argv[1]) == "--domes")
    {
        domes();
        std::printf("%s\n", failures ? "domes: FAILED" : "domes: all passed");
        return failures ? 1 : 0;
    }
    const double H = kHeight;

    expect("rect 1 x 0.5", downLight("RectLight", "        float inputs:width = 1\n        float inputs:height = 0.5\n"),
           rectIrradiance(1.0, 1.0, 0.5, H));
    expectGuided("rect 1 x 0.5", downLight("RectLight", "        float inputs:width = 1\n        float inputs:height = 0.5\n"),
           rectIrradiance(1.0, 1.0, 0.5, H));
    expect("rect, normalized", downLight("RectLight",
                                          "        float inputs:width = 2\n        float inputs:height = 1\n"
                                          "        bool inputs:normalize = 1\n        float inputs:intensity = 2\n"),
           rectIrradiance(2.0 / 2.0, 2.0, 1.0, H));
    expect("rect, exposure 1", downLight("RectLight", "        float inputs:exposure = 1\n"),
           rectIrradiance(2.0, 1.0, 1.0, H));
    expect("disk r 0.5", downLight("DiskLight", "        float inputs:radius = 0.5\n"),
           kPi * 0.25 / (0.25 + H * H));
    expect("sphere r 0.3", downLight("SphereLight", "        float inputs:radius = 0.3\n"),
           kPi * (0.3 / H) * (0.3 / H));
    expectGuided("sphere r 0.3", downLight("SphereLight", "        float inputs:radius = 0.3\n"),
           kPi * (0.3 / H) * (0.3 / H));
    expect("point (sphere r 0)", downLight("SphereLight", "        float inputs:radius = 0\n"), 1.0 / (H * H));
    expect("cylinder r 0.1 l 2", downLight("CylinderLight", "        float inputs:radius = 0.1\n        float inputs:length = 2\n"),
           cylinderIrradiance(1.0, 0.1, 2.0, H));
    expectRough("sphere r 0.3", downLight("SphereLight", "        float inputs:radius = 0.3\n"),
                kPi * (0.3 / H) * (0.3 / H));
    expectRough("rect 1 x 1", downLight("RectLight", ""), rectIrradiance(1.0, 1.0, 1.0, H));
    expectRough("disk r 0.5", downLight("DiskLight", "        float inputs:radius = 0.5\n"),
                kPi * 0.25 / (0.25 + H * H));
    expectRough("cylinder r 0.1 l 2",
                downLight("CylinderLight", "        float inputs:radius = 0.1\n        float inputs:length = 2\n"),
                cylinderIrradiance(1.0, 0.1, 2.0, H));
    // A long tube close to the plane and two lamps far off: a sphere round the tube holds the point, which is
    // what the light tree would judge it by.
    {
        std::string all = "    def CylinderLight \"Tube\"\n    {\n        float inputs:radius = 0.03\n"
                          "        float inputs:length = 8\n        double3 xformOp:translate = (0, 0.3, 0)\n"
                          "        uniform token[] xformOpOrder = [\"xformOp:translate\"]\n    }";
        double sum = cylinderIrradiance(1.0, 0.03, 8.0, 0.3);
        for (const int side : {-1, 1})
        {
            all += "\n    def SphereLight \"Lamp" + std::string(side < 0 ? "A" : "B") +
                   "\"\n    {\n        float inputs:radius = 0.2\n        float inputs:intensity = 20\n"
                   "        double3 xformOp:translate = (" + std::to_string(3 * side) +
                   ", 4, 0)\n        uniform token[] xformOpOrder = [\"xformOp:translate\"]\n    }";
            sum += kPi * 20.0 * 0.04 / 25.0 * 0.8;
        }
        // Its light falls off within the square the camera sees: a narrower one, of 0.001.
        const int focalLength = gFocalLength;
        gFocalLength = 400000;
        expect("a tube close by, two lamps", all, sum, 0.01);
        expectRough("a tube close by, two lamps", all, sum, 0.01);
        gFocalLength = focalLength;
    }
    // Several at once, large and small, near and far, one of them a mesh: next event estimation chooses among
    // them, and BSDF rays that meet one are weighed by how it does.
    {
        struct Ball
        {
            double x, y, z, radius, radiance;
        };
        const Ball balls[] = {{1.5, 1.0, 0.0, 0.5, 1.0}, {-3.0, 4.0, 1.0, 1.0, 6.0}, {0.0, 0.8, -1.0, 0.1, 8.0},
                              {-0.5, 9.0, 2.0, 0.2, 90.0}};
        std::string all = downLight("RectLight", "        float inputs:width = 1\n        float inputs:height = 0.5\n");
        double sum = rectIrradiance(1.0, 1.0, 0.5, H);
        for (int i = 0; i < 4; ++i)
        {
            const Ball& b = balls[i];
            char text[300];
            std::snprintf(text, sizeof(text),
                          "\n    def SphereLight \"Ball%d\"\n    {\n        float inputs:radius = %g\n"
                          "        float inputs:intensity = %g\n        double3 xformOp:translate = (%g, %g, %g)\n"
                          "        uniform token[] xformOpOrder = [\"xformOp:translate\"]\n    }",
                          i, b.radius, b.radiance, b.x, b.y, b.z);
            all += text;
            const double d2 = b.x * b.x + b.y * b.y + b.z * b.z;
            sum += kPi * b.radiance * b.radius * b.radius / d2 * b.y / std::sqrt(d2);
        }
        expect("a rect and four spheres", all, sum, 0.005);
        expectGuided("a rect and four spheres", all, sum);
        expectRough("a rect and four spheres", all, sum, 0.005);
        // A square that glows, beside what the camera sees: one over a corner of which the point is, but for the
        // strips next to the point.
        all += R"(
    def Mesh "Glow" (
        prepend apiSchemas = ["MaterialBindingAPI"]
    )
    {
        rel material:binding = </World/Glowing>
        uniform bool doubleSided = 1
        int[] faceVertexCounts = [4]
        int[] faceVertexIndices = [0, 1, 2, 3]
        point3f[] points = [(0.3, 3, 0.3), (2.1, 3, 0.3), (2.1, 3, 2.1), (0.3, 3, 2.1)]
    }
    def Material "Glowing"
    {
        token outputs:mtlx:surface.connect = </World/Glowing/Surface.outputs:out>
        def Shader "Surface"
        {
            uniform token info:id = "ND_open_pbr_surface_surfaceshader"
            float inputs:base_weight = 0
            float inputs:specular_weight = 0
            float inputs:emission_luminance = 1
            color3f inputs:emission_color = (1, 1, 1)
            token outputs:out
        }
    })";
        // It hides none of the balls.
        const double square = cornerFormFactor(0.7, 0.7) - 2.0 * cornerFormFactor(0.1, 0.7) + cornerFormFactor(0.1, 0.1);
        expect("and a square that glows", all, sum + kPi * square, 0.005);
        expectRough("and a square that glows", all, sum + kPi * square, 0.005);
    }
    // Lights of a few seconds of arc to a few minutes: their solid angle is a small difference, or the
    // sum of one. With normalize on what they cast does not go by their size.
    const auto tiny = [](const char* format, double size) {
        char text[128];
        std::snprintf(text, sizeof(text), format, size);
        return std::string(text);
    };
    for (const double radius : {5e-3, 1e-3, 5e-4, 1e-4})
        expect(tiny("sphere, radius %g", radius),
               downLight("SphereLight", tiny("        float inputs:radius = %g\n", radius) +
                                            "        float inputs:intensity = 16\n        bool inputs:normalize = 1\n"),
               16.0 / (4.0 * H * H));
    for (const double side : {1e-2, 3e-3, 1e-3, 2e-4})
        expect(tiny("rect, side %g", side),
               downLight("RectLight", tiny("        float inputs:width = %g\n", side) +
                                          tiny("        float inputs:height = %g\n", side) +
                                          "        float inputs:intensity = 4\n        bool inputs:normalize = 1\n"),
               4.0 / (H * H));
    for (const double angle : {0.53, 0.1, 0.03, 0.01})
        expect(tiny("distant, %g degrees", angle),
               "    def DistantLight \"Light\"\n    {\n" + tiny("        float inputs:angle = %g\n", angle) +
                   tiny("        float inputs:intensity = %.9g\n",
                        1.0 / (kPi * std::pow(std::sin(0.5 * angle * kPi / 180.0), 2.0))) +
                   "        float xformOp:rotateX = -90\n"
                   "        uniform token[] xformOpOrder = [\"xformOp:rotateX\"]\n    }",
               1.0);
    // Sixteen rect lights that tile the 1 x 0.5 one: the same irradiance. With this many, BSDF rays
    // find the lights they hit through the light tree's bounds instead of testing each.
    {
        std::string tiles;
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j)
                tiles += "    def RectLight \"Light" + std::to_string(i * 4 + j) +
                         "\"\n    {\n        float inputs:width = 0.25\n        float inputs:height = 0.125\n"
                         "        double3 xformOp:translate = (" + std::to_string(-0.375 + 0.25 * i) + ", " +
                         std::to_string(kHeight) + ", " + std::to_string(-0.1875 + 0.125 * j) +
                         ")\n        float xformOp:rotateX = -90\n"
                         "        uniform token[] xformOpOrder = [\"xformOp:translate\", \"xformOp:rotateX\"]\n    }\n";
        expect("16 rects as one 1 x 0.5", tiles, rectIrradiance(1.0, 1.0, 0.5, H));
        expectGuided("16 rects as one 1 x 0.5", tiles, rectIrradiance(1.0, 1.0, 0.5, H));
        expectRough("16 rects as one 1 x 0.5", tiles, rectIrradiance(1.0, 1.0, 0.5, H));
    }
    // Distant lights: UsdLux's fallback intensity is 50000, so it is set.
    // A distant light 30 degrees off the normal, 5 degrees wide: irradiance cos(30) with
    // normalize on; the cone's spread changes it by under 0.1%.
    expect("distant 30 deg, normalized",
           "    def DistantLight \"Light\"\n    {\n        float inputs:angle = 5\n        float inputs:intensity = 1\n"
           "        bool inputs:normalize = 1\n        float xformOp:rotateX = -60\n"
           "        uniform token[] xformOpOrder = [\"xformOp:rotateX\"]\n    }",
           std::cos(30.0 * kPi / 180.0));
    expectGuided("distant 30 deg, normalized",
           "    def DistantLight \"Light\"\n    {\n        float inputs:angle = 5\n        float inputs:intensity = 1\n"
           "        bool inputs:normalize = 1\n        float xformOp:rotateX = -60\n"
           "        uniform token[] xformOpOrder = [\"xformOp:rotateX\"]\n    }",
           std::cos(30.0 * kPi / 180.0));
    expect("distant, delta",
           "    def DistantLight \"Light\"\n    {\n        float inputs:angle = 0\n        float inputs:intensity = 1\n"
           "        float xformOp:rotateX = -90\n        uniform token[] xformOpOrder = [\"xformOp:rotateX\"]\n    }",
           1.0);
    // Wide discs, normalized: UsdLux's size factor keeps a surface facing the light at its intensity up
    // to a hemisphere. Past it the factor is pi (2 - sin^2), and the plane sees no more than pi.
    const auto wideDistant = [](int angle) {
        return "    def DistantLight \"Light\"\n    {\n        float inputs:angle = " + std::to_string(angle) +
               "\n        float inputs:intensity = 1\n        bool inputs:normalize = 1\n"
               "        float xformOp:rotateX = -90\n        uniform token[] xformOpOrder = [\"xformOp:rotateX\"]\n    }";
    };
    expect("distant 60 wide, normalized", wideDistant(60), 1.0);
    expect("distant 180 wide, normalized", wideDistant(180), 1.0);
    expect("distant 240 wide, normalized", wideDistant(240), 1.0 / (2.0 - 0.75));
    // The multipliers of a light's effect: the plane is all diffuse.
    expect("rect, diffuse 0.5", downLight("RectLight", "        float inputs:diffuse = 0.5\n"), rectIrradiance(0.5, 1.0, 1.0, H));
    expect("rect, diffuse 0", downLight("RectLight", "        float inputs:diffuse = 0\n"), 0.0);
    expect("rect, specular 0", downLight("RectLight", "        float inputs:specular = 0\n"), rectIrradiance(1.0, 1.0, 1.0, H));
    expect("dome, diffuse 0.5", "    def DomeLight \"Light\"\n    {\n        float inputs:diffuse = 0.5\n    }", 0.5 * kPi);
    expect("distant, diffuse 0.5",
           "    def DistantLight \"Light\"\n    {\n        float inputs:angle = 0\n        float inputs:intensity = 1\n"
           "        float inputs:diffuse = 0.5\n        float xformOp:rotateX = -90\n"
           "        uniform token[] xformOpOrder = [\"xformOp:rotateX\"]\n    }",
           0.5);
    // Shaping: a cone of 20 degrees pointed 60 degrees away from the plane's point lights
    // nothing there; one of 60 degrees straight down leaves it unchanged.
    expect("spot, outside its cone",
           "    def SphereLight \"Light\" (\n        prepend apiSchemas = [\"ShapingAPI\"]\n    )\n    {\n"
           "        float inputs:radius = 0.1\n        float inputs:shaping:cone:angle = 20\n"
           "        double3 xformOp:translate = (0, 2, 0)\n        float xformOp:rotateX = -30\n"
           "        uniform token[] xformOpOrder = [\"xformOp:translate\", \"xformOp:rotateX\"]\n    }",
           0.0);
    expect("spot, inside its cone",
           "    def SphereLight \"Light\" (\n        prepend apiSchemas = [\"ShapingAPI\"]\n    )\n    {\n"
           "        float inputs:radius = 0.1\n        float inputs:shaping:cone:angle = 60\n"
           "        double3 xformOp:translate = (0, 2, 0)\n        float xformOp:rotateX = -90\n"
           "        uniform token[] xformOpOrder = [\"xformOp:translate\", \"xformOp:rotateX\"]\n    }",
           kPi * (0.1 / H) * (0.1 / H));

    // Cones of 90 degrees and more, on a small sphere light turned by rotateX: at 90 its axis points up,
    // 180 degrees from the plane's point; at 0 it is level, 90 degrees from it.
    const auto wideCone = [](int rotate, const std::string& cone) {
        return "    def SphereLight \"Light\" (\n        prepend apiSchemas = [\"ShapingAPI\"]\n    )\n    {\n"
               "        float inputs:radius = 0.1\n" + cone +
               "        double3 xformOp:translate = (0, 2, 0)\n        float xformOp:rotateX = " + std::to_string(rotate) +
               "\n        uniform token[] xformOpOrder = [\"xformOp:translate\", \"xformOp:rotateX\"]\n    }";
    };
    const double small = kPi * (0.1 / H) * (0.1 / H);
    expect("cone 90, facing away", wideCone(90, "        float inputs:shaping:cone:angle = 90\n"), 0.0);
    expect("cone by default, facing away", wideCone(90, ""), 0.0);  // UsdLux's fallback is 90
    expect("cone 120, facing away", wideCone(90, "        float inputs:shaping:cone:angle = 120\n"), 0.0);
    expect("cone 120, level", wideCone(0, "        float inputs:shaping:cone:angle = 120\n"), small);
    expect("cone 180, facing away", wideCone(90, "        float inputs:shaping:cone:angle = 180\n"), small);
    // Softness 1 eases in over the whole cone, so halfway out half is left.
    expect("cone 180, soft, level",
           wideCone(0, "        float inputs:shaping:cone:angle = 180\n        float inputs:shaping:cone:softness = 1\n"),
           0.5 * small);

    // Emissive meshes: a quad of OpenPBR emission, sampled through the light tree like a rect
    // light of the same radiance. It is beside the point under test, out of the camera's view:
    // x in [0.75, 1.25], z in [-0.25, 0.25], so from the point under the origin it is the corner
    // rectangle [0, 1.25] less [0, 0.75], twice for z.
    const double offsetRect = 2.0 * kPi * (cornerFormFactor(1.25 / H, 0.25 / H) - cornerFormFactor(0.75 / H, 0.25 / H));
    const std::string quad =
        "    def Mesh \"Panel\" (\n        prepend apiSchemas = [\"MaterialBindingAPI\"]\n    )\n    {\n"
        "        rel material:binding = </World/Glow>\n"
        "        int[] faceVertexCounts = [4]\n        int[] faceVertexIndices = [0, 1, 2, 3]\n"
        "        point3f[] points = [(0.75, 2, -0.25), (1.25, 2, -0.25), (1.25, 2, 0.25), (0.75, 2, 0.25)]\n    }\n"
        "    def Material \"Glow\"\n    {\n"
        "        token outputs:mtlx:surface.connect = </World/Glow/Surface.outputs:out>\n"
        "        def Shader \"Surface\"\n        {\n"
        "            uniform token info:id = \"ND_open_pbr_surface_surfaceshader\"\n"
        "            color3f inputs:base_color = (0, 0, 0)\n            float inputs:specular_weight = 0\n"
        "            float inputs:emission_luminance = 3\n            color3f inputs:emission_color = (1, 1, 1)\n"
        "            token outputs:out\n        }\n    }";
    // A scene without lights gets a default dome; a light of intensity 0 keeps it out.
    expect("emissive quad", quad + "\n    def DistantLight \"Off\"\n    {\n        float inputs:intensity = 0\n    }",
           3.0 * offsetRect);
    // Facing away from the point it is not sampled as a light, but BSDF rays still see its back
    // (emission is two-sided); double-sided, it is sampled from both sides.
    std::string flipped = quad;
    flipped.replace(flipped.find("[0, 1, 2, 3]"), 12, "[3, 2, 1, 0]");
    expect("emissive quad, facing away", flipped + "\n    def DistantLight \"Off\"\n    {\n        float inputs:intensity = 0\n    }",
           3.0 * offsetRect);
    std::string twoSided = flipped;
    twoSided.replace(twoSided.find("        int[] faceVertexCounts"), 0, "        uniform bool doubleSided = 1\n");
    // Close to the surface, beside the camera's view of the origin: shadow rays start a little off the
    // surface and must not end behind the light they go to. The camera sees a square
    // of 0.001, as the irradiance changes quickly beside the quad.
    gFocalLength = 400000;
    for (const double height : {0.05, 0.01})
    {
        const std::string y = std::to_string(height);
        std::string close = quad;
        const size_t at = close.find("point3f[] points = [");
        close.replace(at, close.find(']', at + 20) + 1 - at,
                      "point3f[] points = [(0.02, " + y + ", -0.2), (0.4, " + y + ", -0.2), (0.4, " + y +
                          ", 0.2), (0.02, " + y + ", 0.2)]");
        expect("emissive quad, " + y.substr(0, 4) + " above",
               close + "\n    def DistantLight \"Off\"\n    {\n        float inputs:intensity = 0\n    }",
               2.0 * kPi * 3.0 *
                   (cornerFormFactor(0.4 / height, 0.2 / height) - cornerFormFactor(0.02 / height, 0.2 / height)));
    }
    gFocalLength = 2000;
    expect("emissive quad, double-sided", twoSided + "\n    def DistantLight \"Off\"\n    {\n        float inputs:intensity = 0\n    }",
           3.0 * offsetRect);
    // Several at once: the tree's two emitters (the quad, a rect light over the point) against a
    // distant light.
    expect("quad, rect light and distant",
           quad +
               "\n" + downLight("RectLight", "        float inputs:width = 1\n        float inputs:height = 0.5\n") +
               "\n    def DistantLight \"Sun\"\n    {\n        float inputs:angle = 2\n        float inputs:intensity = 0.5\n"
               "        bool inputs:normalize = 1\n        float xformOp:rotateX = -90\n"
               "        uniform token[] xformOpOrder = [\"xformOp:rotateX\"]\n    }",
           3.0 * offsetRect + rectIrradiance(1.0, 1.0, 0.5, H) + 0.5);

    // Authored face-varying normals on a mesh of triangles only (Hydra reports their
    // triangulation as unchanged): tilted 60 degrees, they halve a light from straight above.
    {
        std::string n = "(0.8660254, 0.5, 0)";
        std::string normals;
        for (int i = 0; i < 6; ++i)
            normals += (i ? ", " : "") + n;
        expect("face-varying normals on triangles",
               "\n    def Mesh \"Tilted\" (\n        prepend apiSchemas = [\"MaterialBindingAPI\"]\n    )\n    {\n"
               "        rel material:binding = </World/White>\n"
               "        int[] faceVertexCounts = [3, 3]\n        int[] faceVertexIndices = [0, 1, 2, 0, 2, 3]\n"
               "        point3f[] points = [(-20, 0.01, -20), (-20, 0.01, 20), (20, 0.01, 20), (20, 0.01, -20)]\n"
               "        normal3f[] normals = [" + normals + "] (\n            interpolation = \"faceVarying\"\n        )\n    }\n"
               "    def DistantLight \"Sun\"\n    {\n        float inputs:angle = 0.5\n        float inputs:intensity = 1\n"
               "        bool inputs:normalize = 1\n        float xformOp:rotateX = -90\n"
               "        uniform token[] xformOpOrder = [\"xformOp:rotateX\"]\n    }",
               0.5);
    }

    // A black cut-out of opacity 0.3 between the plane and a rect light: shadow rays and BSDF
    // rays pass it 70% of the way, and so do camera rays (it shows black the rest), 0.49 in all.
    expect("rect behind a cut-out",
           downLight("RectLight", "        float inputs:width = 1\n        float inputs:height = 0.5\n") +
               "\n    def Mesh \"Screen\" (\n        prepend apiSchemas = [\"MaterialBindingAPI\"]\n    )\n    {\n"
               "        rel material:binding = </World/ScreenLook>\n"
               "        int[] faceVertexCounts = [4]\n        int[] faceVertexIndices = [0, 1, 2, 3]\n"
               "        point3f[] points = [(-20, 1, -20), (20, 1, -20), (20, 1, 20), (-20, 1, 20)]\n    }\n"
               "    def Material \"ScreenLook\"\n    {\n"
               "        token outputs:mtlx:surface.connect = </World/ScreenLook/Surface.outputs:out>\n"
               "        def Shader \"Surface\"\n        {\n"
               "            uniform token info:id = \"ND_open_pbr_surface_surfaceshader\"\n"
               "            color3f inputs:base_color = (0, 0, 0)\n            float inputs:specular_weight = 0\n"
               "            float inputs:geometry_opacity = 0.3\n            token outputs:out\n        }\n    }",
           0.49 * rectIrradiance(1.0, 1.0, 0.5, H));

    // IES profiles on a point light, quadrant-symmetric: C0 4, 3, 2, 1 candela at 0, 30, 60
    // and 90 degrees from the axis, C90 twice that. Light space X is world X and light space Y
    // world -Z, so a light at (-s, H, s) sees the point along C45, where the profile is 1.5 C0
    // (between the mirror planes it is linear in phi; the camera's patch straddling a mirror
    // plane would average across its kink). Irradiance from candela I at theta off the axis:
    // I cos(theta)^3 / H^2.
    {
        const std::string ies = "light_test.ies";
        std::ofstream(ies) << "IESNA:LM-63-2002\n[TEST] usdcc-render light_test\nTILT=NONE\n"
                              "1 1000 1 4 2 1 1 0 0 0\n1 1 100\n0 30 60 90\n0 90\n4 3 2 1\n8 6 4 2\n";
        const auto iesLight = [&](double theta, const std::string& inputs) {
            const double s = H * std::tan(theta) / std::sqrt(2.0);
            return "    def SphereLight \"Light\" (\n        prepend apiSchemas = [\"ShapingAPI\"]\n    )\n    {\n"
                   "        float inputs:radius = 0\n        asset inputs:shaping:ies:file = @" + ies + "@\n" + inputs +
                   "        double3 xformOp:translate = (" + std::to_string(-s) + ", " + std::to_string(H) + ", " +
                   std::to_string(s) + ")\n        float xformOp:rotateX = -90\n"
                   "        uniform token[] xformOpOrder = [\"xformOp:translate\", \"xformOp:rotateX\"]\n    }";
        };
        const double c30 = std::cos(kPi / 6.0), c60 = 0.5;
        expect("IES, 30 degrees", iesLight(kPi / 6.0, ""), 1.5 * 3.0 * c30 * c30 * c30 / (H * H));
        expect("IES, 60 degrees", iesLight(kPi / 3.0, ""), 1.5 * 2.0 * c60 * c60 * c60 / (H * H));
        expect("IES, angle scale 0.5", iesLight(kPi / 6.0, "        float inputs:shaping:ies:angleScale = 0.5\n"),
               1.5 * 2.0 * c30 * c30 * c30 / (H * H));
        // The profile covers a hemisphere, so its mean is over that: the integral of
        // 1.5 * (4 - 6 theta / pi) sin(theta), which is 1.5 (4 - 6 / pi).
        const double mean = 1.5 * (4.0 - 6.0 / kPi);
        expect("IES, normalized", iesLight(kPi / 6.0, "        bool inputs:shaping:ies:normalize = 1\n"),
               1.5 * 3.0 / mean * c30 * c30 * c30 / (H * H));
        // One that covers the sphere, of 2 candela below and 4 above, has the mean over that: 3.
        const std::string sphere = "light_test_sphere.ies";
        std::ofstream(sphere) << "IESNA:LM-63-2002\n[TEST] usdcc-render light_test\nTILT=NONE\n"
                                 "1 1000 1 4 1 1 1 0 0 0\n1 1 100\n0 89.99 90.01 180\n0\n2 2 4 4\n";
        expect("IES of a sphere, normalized",
               "    def SphereLight \"Light\" (\n        prepend apiSchemas = [\"ShapingAPI\"]\n    )\n    {\n"
               "        float inputs:radius = 0\n        asset inputs:shaping:ies:file = @" + sphere + "@\n"
               "        bool inputs:shaping:ies:normalize = 1\n        double3 xformOp:translate = (0, 2, 0)\n"
               "        float xformOp:rotateX = -90\n"
               "        uniform token[] xformOpOrder = [\"xformOp:translate\", \"xformOp:rotateX\"]\n    }",
               2.0 / 3.0 / (H * H));
    }

    // Light linking: a rect light whose collection leaves the plane out lights nothing.
    expect("light linking, plane excluded",
           downLight("RectLight", "        rel collection:lightLink:excludes = </World/Plane>\n"), 0.0);
    // Shadow linking: a point light at (-2, 2, 0) and a blocker halfway, out of the camera's
    // view, whose shadow covers the point. Irradiance unshadowed: H / d^3.
    {
        const std::string blocker =
            "\n    def Mesh \"Blocker\"\n    {\n"
            "        int[] faceVertexCounts = [4]\n        int[] faceVertexIndices = [0, 1, 2, 3]\n"
            "        point3f[] points = [(-1.2, 1, -0.2), (-0.8, 1, -0.2), (-0.8, 1, 0.2), (-1.2, 1, 0.2)]\n    }";
        const auto point = [&](const std::string& inputs) {
            return "    def SphereLight \"Light\"\n    {\n        float inputs:radius = 0\n" + inputs +
                   "        double3 xformOp:translate = (-2, " + std::to_string(H) + ", 0)\n"
                   "        uniform token[] xformOpOrder = [\"xformOp:translate\"]\n    }";
        };
        const double d = std::sqrt(4.0 + H * H);
        expect("shadow, blocked", point("") + blocker, 0.0);
        expect("shadow linking, blocker excluded",
               point("        rel collection:shadowLink:excludes = </World/Blocker>\n") + blocker, H / (d * d * d));
        expect("shadow linking, only the blocker",
               point("        uniform bool collection:shadowLink:includeRoot = 0\n"
                     "        rel collection:shadowLink:includes = </World/Blocker>\n") + blocker,
               0.0);

        // More collections than an instance mask of the GPU has bits. Lights in the same place, each
        // with a collection of its own (Hydra makes one of those that say the same, so each leaves
        // out another prim that is not there): the blocker is left out of every third, whose light arrives.
        // With light links too, whose collections come between those of the shadows, all let the
        // plane be lit but the first two of every six.
        const auto linked = [&](int count, bool lightLinks) {
            std::string all;
            for (int i = 0; i < count; ++i)
            {
                const auto without = [i](const std::string& link, bool leaveOut, const std::string& prim) {
                    return "        rel collection:" + link + ":excludes = [" + (leaveOut ? prim + ", " : "") +
                           "</World/" + link + std::to_string(i) + ">]\n";
                };
                std::string light = point(without("shadowLink", i % 3 == 0, "</World/Blocker>") +
                                          (lightLinks ? without("lightLink", i % 6 < 2, "</World/Plane>") : ""));
                const std::string name = "\"Light\"";
                all += light.replace(light.find(name), name.size(), "\"Light" + std::to_string(i) + "\"") + "\n";
            }
            return all;
        };
        const double one = H / (d * d * d);
        expect("shadow linking, 7 collections", linked(7, false) + blocker, 3 * one);
        expect("shadow linking, 8 collections", linked(8, false) + blocker, 3 * one);
        expect("shadow linking, 31 collections", linked(31, false) + blocker, 11 * one);
        expect("shadow and light linking, 7 each", linked(7, true) + blocker, one);
        expect("shadow and light linking, 15 each", linked(15, true) + blocker, 2 * one);
        // The other ways a shadow ray is traced: past a cut-out, against curves, and while things move.
        const std::string half =
            "\n    def Material \"Half\"\n    {\n"
            "        token outputs:mtlx:surface.connect = </World/Half/Surface.outputs:out>\n"
            "        def Shader \"Surface\"\n        {\n"
            "            uniform token info:id = \"ND_open_pbr_surface_surfaceshader\"\n"
            "            float inputs:geometry_opacity = 0.5\n            token outputs:out\n        }\n    }";
        std::string cutout = blocker;
        cutout.replace(cutout.find("\n    {\n"), 7,
                       " (\n        prepend apiSchemas = [\"MaterialBindingAPI\"]\n    )\n    {\n"
                       "        rel material:binding = </World/Half>\n");
        expect("shadow linking, 31, cut-out", linked(31, false) + cutout + half, (11 + 0.5 * 20) * one);
        const std::string curve =
            "\n    def BasisCurves \"Blocker\"\n    {\n        uniform token type = \"linear\"\n"
            "        int[] curveVertexCounts = [2]\n        point3f[] points = [(-1, 1, -1), (-1, 1, 1)]\n"
            "        float[] widths = [0.3] (interpolation = \"constant\")\n    }";
        expect("shadow linking, 31, curve", linked(31, false) + curve, 11 * one);
        const auto moved = [](std::string prim) {
            return prim.insert(prim.rfind("    }"),
                               "        double3 xformOp:translate.timeSamples = {0: (0, 0, -0.1), 2: (0, 0, 0.1)}\n"
                               "        uniform token[] xformOpOrder = [\"xformOp:translate\"]\n");
        };
        gShutter = true;
        expect("shadow linking, 7, moving", linked(7, false) + moved(blocker), 3 * one);
        expect("shadow linking, 31, moving", linked(31, false) + moved(blocker), 11 * one);
        expect("shadow linking, 31, moving curve", linked(31, false) + moved(curve), 11 * one);
        gShutter = false;
    }

    // Light and shadow linking of instances, which a collection names as the prims they are in the stage. What the
    // camera sees is a white quad half way up to the light, and another instance of it is out of its view.
    {
        const auto light = [](const std::string& name, double intensity, const std::string& without) {
            return "    def RectLight \"" + name + "\"\n    {\n        float inputs:intensity = " +
                   std::to_string(intensity) + "\n        rel collection:lightLink:excludes = </World/" + without +
                   ">\n        double3 xformOp:translate = (0, 2, 0)\n        float xformOp:rotateX = -90\n"
                   "        uniform token[] xformOpOrder = [\"xformOp:translate\", \"xformOp:rotateX\"]\n    }\n";
        };
        const std::string quad =
            "        def Mesh \"Quad\" (\n            prepend apiSchemas = [\"MaterialBindingAPI\"]\n        )\n        {\n"
            "            rel material:binding = </World/White>\n"
            "            int[] faceVertexCounts = [4]\n            int[] faceVertexIndices = [0, 1, 2, 3]\n"
            "            point3f[] points = [(-0.5, 1, -0.5), (-0.5, 1, 0.5), (0.5, 1, 0.5), (0.5, 1, -0.5)]\n        }\n";
        const auto instance = [](const char* name, double x, const char* of) {
            return std::string("    def Xform \"") + name + "\" (\n        inherits = </World/" + of + ">\n"
                   "        instanceable = true\n    )\n    {\n        double3 xformOp:translate = (" +
                   std::to_string(x) + ", 0, 0)\n        uniform token[] xformOpOrder = [\"xformOp:translate\"]\n    }\n";
        };
        const std::string natives =
            "    class Xform \"_Quad\"\n    {\n" + quad + "    }\n" + instance("A", 0.0, "_Quad") + instance("B", 5.0, "_Quad");
        const auto instancer = [&](const char* name) {
            return std::string("    def PointInstancer \"") + name + "\"\n    {\n        rel prototypes = <Quad>\n"
                   "        int[] protoIndices = [0, 0]\n        point3f[] positions = [(0, 0, 0), (5, 0, 0)]\n" + quad + "    }\n";
        };
        const double lit = rectIrradiance(1.0, 1.0, 1.0, 1.0);
        expect("light linking, native instance", natives + light("Light", 1.0, "B"), lit);
        expect("light linking, native, excluded", natives + light("Light", 1.0, "A"), 0.0);
        expect("light linking, point instancer", instancer("Quads") + light("Light", 1.0, "Plane"), lit);
        expect("light linking, points, excluded", instancer("Quads") + light("Light", 1.0, "Quads"), 0.0);
        // A point instancer in native instances: the collection names what is outermost.
        const std::string nested = "    class Xform \"_Set\"\n    {\n" + instancer("Quads") + "    }\n" +
                                   instance("A", 0.0, "_Set") + instance("B", 20.0, "_Set");
        expect("light linking, nested", nested + light("Light", 1.0, "B"), lit);
        expect("light linking, nested, excluded", nested + light("Light", 1.0, "A"), 0.0);

        // Links that are edited reach the instances, also where there are as many collections as before.
        const auto exclude = [](const UsdStageRefPtr& stage, const char* light, const char* prim) {
            stage->GetPrimAtPath(SdfPath("/World").AppendChild(TfToken(light)))
                .GetRelationship(TfToken("collection:lightLink:excludes"))
                .SetTargets({SdfPath("/World").AppendChild(TfToken(prim))});
        };
        gEdit = [&](const UsdStageRefPtr& stage) { exclude(stage, "Light", "B"); };
        expect("light linking, native, edited", natives + light("Light", 1.0, "A"), lit);
        gEdit = [&](const UsdStageRefPtr& stage) { exclude(stage, "Light", "Plane"); };
        expect("light linking, points, edited", instancer("Quads") + light("Light", 1.0, "Quads"), lit);
        gEdit = [&](const UsdStageRefPtr& stage) {
            exclude(stage, "One", "B");
            exclude(stage, "Three", "A");
        };
        expect("light linking, native, swapped", natives + light("One", 1.0, "A") + light("Three", 3.0, "B"), lit);
        gEdit = nullptr;

        // The blocker of the shadow linking above as a native instance.
        const auto point = [](const std::string& without) {
            return "    def SphereLight \"Light\"\n    {\n        float inputs:radius = 0\n"
                   "        rel collection:shadowLink:excludes = </World/" + without + ">\n"
                   "        double3 xformOp:translate = (-2, 2, 0)\n"
                   "        uniform token[] xformOpOrder = [\"xformOp:translate\"]\n    }\n";
        };
        const std::string blockers =
            "    class Xform \"_Blocker\"\n    {\n        def Mesh \"Quad\"\n        {\n"
            "            int[] faceVertexCounts = [4]\n            int[] faceVertexIndices = [0, 1, 2, 3]\n"
            "            point3f[] points = [(-1.2, 1, -0.2), (-0.8, 1, -0.2), (-0.8, 1, 0.2), (-1.2, 1, 0.2)]\n"
            "        }\n    }\n" + instance("A", 0.0, "_Blocker") + instance("B", 5.0, "_Blocker");
        expect("shadow linking, native instance", blockers + point("B"), 0.0);
        expect("shadow linking, native, excluded", blockers + point("A"), kHeight / std::pow(8.0, 1.5));
    }

    // Lights that are instanced: one for each instance, where the instance puts it and of its size.
    {
        // A sphere light of radius r at p lights the origin of the plane by pi (r / |p|)^2 cos.
        const auto sphere = [](double r, double x, double y) {
            const double d2 = x * x + y * y;
            return kPi * r * r / d2 * y / std::sqrt(d2);
        };
        const std::string lamp = "        def SphereLight \"Light\"\n        {\n            float inputs:radius = 0.3\n"
                                 "            double3 xformOp:translate = (0, 2, 0)\n"
                                 "            uniform token[] xformOpOrder = [\"xformOp:translate\"]\n        }\n";
        // The second instance is twice the size: its light is twice as far up and as large.
        const std::string instancer = "    def PointInstancer \"Lamps\"\n    {\n"
                                      "        rel prototypes = </World/Lamps/Lamp>\n"
                                      "        int[] protoIndices = [0, 0]\n"
                                      "        point3f[] positions = [(1, 0, 0), (-1, 0, 0)]\n"
                                      "        float3[] scales = [(1, 1, 1), (2, 2, 2)]\n"
                                      "        def Xform \"Lamp\"\n        {\n" + lamp + "        }\n    }";
        const double two = sphere(0.3, 1.0, 2.0) + sphere(0.6, 1.0, 4.0);
        expect("lights of a point instancer", instancer, two);
        expectRough("lights of a point instancer", instancer, two);

        const auto instance = [](const char* name, double x) {
            return std::string("    def Xform \"") + name + "\" (\n        inherits = </World/_Lamp>\n"
                   "        instanceable = true\n    )\n    {\n        double3 xformOp:translate = (" +
                   std::to_string(x) + ", 0, 0)\n        uniform token[] xformOpOrder = [\"xformOp:translate\"]\n    }\n";
        };
        expect("lights of native instances",
               "    class Xform \"_Lamp\"\n    {\n" + lamp + "    }\n" + instance("A", 1.0) + instance("B", -1.5),
               sphere(0.3, 1.0, 2.0) + sphere(0.3, 1.5, 2.0));

        // The instancer moves: its lights go with it, without the scene being read again.
        gEdit = [](const UsdStageRefPtr& stage) {
            stage->GetPrimAtPath(SdfPath("/World/Lamps"))
                .CreateAttribute(TfToken("xformOp:translate"), SdfValueTypeNames->Double3)
                .Set(GfVec3d(2.0, 0.0, 0.0));
            stage->GetPrimAtPath(SdfPath("/World/Lamps"))
                .CreateAttribute(TfToken("xformOpOrder"), SdfValueTypeNames->TokenArray)
                .Set(VtTokenArray{TfToken("xformOp:translate")});
        };
        expect("lights of a moved instancer", instancer, sphere(0.3, 3.0, 2.0) + sphere(0.6, 1.0, 4.0));
        // And one of its instances.
        gEdit = [](const UsdStageRefPtr& stage) {
            stage->GetPrimAtPath(SdfPath("/World/Lamps"))
                .GetAttribute(TfToken("positions"))
                .Set(VtVec3fArray{GfVec3f(0.0f, 0.0f, 0.0f), GfVec3f(-1.0f, 0.0f, 0.0f)});
        };
        expect("lights of moved instances", instancer, sphere(0.3, 0.0, 2.0) + sphere(0.6, 1.0, 4.0));
        gEdit = nullptr;
    }

    {
        // A mesh that is a light (UsdLux's MeshLightAPI): a quad at the lights' height that faces down, beside
        // what the camera sees. It lights as a rect light of its size and radiance does.
        const double H = kHeight, x0 = 0.25;
        const auto quad = [&](const std::string& more, double w = 1.0, double h = 1.0,
                              const char* schemas = "\"MeshLightAPI\"") {
            char points[160];
            std::snprintf(points, sizeof(points), "[(%g, 0, %g), (%g, 0, %g), (%g, 0, %g), (%g, 0, %g)]", x0, -0.5 * h,
                          x0 + w, -0.5 * h, x0 + w, 0.5 * h, x0, 0.5 * h);
            return std::string("    def Mesh \"Light\" (\n        prepend apiSchemas = [") + schemas +
                   "]\n    )\n    {\n        int[] faceVertexCounts = [4]\n        int[] faceVertexIndices = [0, 1, 2, 3]\n"
                   "        point3f[] points = " + points + "\n        uniform token subdivisionScheme = \"none\"\n" +
                   more + "    }\n";
        };
        // The irradiance at the origin from a strip of radiance L at the height, from x = from to x = to and
        // of depth h about the x axis.
        const auto strip = [&](double L, double from, double to, double h = 1.0) {
            return 2.0 * kPi * L * (cornerFormFactor(to / H, 0.5 * h / H) - cornerFormFactor(from / H, 0.5 * h / H));
        };
        const std::string up = "        double3 xformOp:translate = (0, " + std::to_string(H) +
                               ", 0)\n        uniform token[] xformOpOrder = [\"xformOp:translate\"]\n";
        expect("mesh light", quad(up), strip(1.0, x0, x0 + 1.0));
        expectRough("mesh light", quad(up), strip(1.0, x0, x0 + 1.0));
        expect("mesh light, intensity and exposure",
               quad(up + "        float inputs:intensity = 3\n        float inputs:exposure = 1\n"),
               strip(6.0, x0, x0 + 1.0));
        expect("mesh light, its colour", quad(up + "        color3f inputs:color = (0.25, 1, 1)\n"),
               strip(0.25, x0, x0 + 1.0));
        // Normalized, it gives the light of its intensity whatever its size, which is that in the scene.
        expect("mesh light, normalized", quad(up + "        bool inputs:normalize = 1\n", 1.0, 0.5),
               strip(2.0, x0, x0 + 1.0, 0.5));
        expect("mesh light, normalized and scaled",
               quad("        bool inputs:normalize = 1\n        double3 xformOp:translate = (0, " + std::to_string(H) +
                    ", 0)\n        float3 xformOp:scale = (2, 1, 2)\n"
                    "        uniform token[] xformOpOrder = [\"xformOp:translate\", \"xformOp:scale\"]\n"),
               strip(0.25, 2.0 * x0, 2.0 * (x0 + 1.0), 2.0));

        // With a material: what that glows of gives the light its colour, or is there beside it, or is not there.
        const auto material = [](const char* name, const std::string& inputs, const std::string& shaders = "") {
            return std::string("    def Material \"") + name + "\"\n    {\n        token outputs:mtlx:surface.connect = </World/" +
                   name + "/Surface.outputs:out>\n        def Shader \"Surface\"\n        {\n"
                   "            uniform token info:id = \"ND_open_pbr_surface_surfaceshader\"\n" + inputs +
                   "            token outputs:out\n        }\n" + shaders + "    }\n";
        };
        const std::string glowing = material("Glowing", "            float inputs:emission_luminance = 4\n"
                                                         "            color3f inputs:emission_color = (0.5, 1, 1)\n");
        const std::string dull = material("Dull", "            color3f inputs:base_color = (0.5, 0.5, 0.5)\n");
        const auto lit = [&](const char* to, const std::string& more) {
            return quad(up + "        rel material:binding = </World/" + to + ">\n        float inputs:intensity = 2\n" + more,
                        1.0, 1.0, "\"MeshLightAPI\", \"MaterialBindingAPI\"");
        };
        expect("mesh light, tinted by its glow", lit("Glowing", "") + glowing, strip(2.0 * 0.5, x0, x0 + 1.0));
        expect("mesh light, nothing glows", lit("Dull", "") + dull, strip(2.0, x0, x0 + 1.0));
        expect("mesh light, beside its glow",
               lit("Glowing", "        uniform token light:materialSyncMode = \"independent\"\n") + glowing,
               strip(2.0 + 4.0 * 0.5, x0, x0 + 1.0));
        expect("mesh light, without its material",
               lit("Glowing", "        uniform token light:materialSyncMode = \"noMaterialResponse\"\n") + glowing,
               strip(2.0, x0, x0 + 1.0));

        // A glow that is read where the surface is hit, here from a primvar: the same, by the rays that hit it.
        const std::string read = material(
            "Read", "            float inputs:emission_luminance = 4\n"
                    "            color3f inputs:emission_color.connect = </World/Read/Glow.outputs:out>\n",
            "        def Shader \"Glow\"\n        {\n            uniform token info:id = \"ND_geompropvalue_color3\"\n"
            "            string inputs:geomprop = \"glow\"\n            color3f outputs:out\n        }\n");
        const std::string glow = "        color3f primvars:glow = (0.5, 1, 1) (\n            interpolation = \"constant\"\n        )\n";
        expect("mesh light, tinted by a glow read", lit("Read", glow) + read, strip(2.0 * 0.5, x0, x0 + 1.0));
        expect("mesh light, beside a glow read",
               lit("Read", glow + "        uniform token light:materialSyncMode = \"independent\"\n") + read,
               strip(2.0 + 4.0 * 0.5, x0, x0 + 1.0));

        // A quad of a point instancer, twice: each is a light.
        const std::string instancer =
            "    def PointInstancer \"Panels\"\n    {\n        rel prototypes = </World/Panels/Light>\n"
            "        int[] protoIndices = [0, 0]\n        point3f[] positions = [(0.75, " + std::to_string(H) +
            ", 0), (-2.5, " + std::to_string(H) + ", 0)]\n" + quad("") + "    }\n";
        expect("mesh lights of a point instancer", instancer, strip(1.0, 1.0, 2.0) + strip(1.0, 1.25, 2.25));

        // Another intensity shows.
        gEdit = [](const UsdStageRefPtr& stage) {
            stage->GetPrimAtPath(SdfPath("/World/Light"))
                .CreateAttribute(TfToken("inputs:intensity"), SdfValueTypeNames->Float)
                .Set(3.0f);
        };
        expect("mesh light, intensity edited", quad(up), strip(3.0, x0, x0 + 1.0));
        // A normalized one made larger gives the light it gave, from more of a surface.
        gEdit = [](const UsdStageRefPtr& stage) {
            const UsdPrim light = stage->GetPrimAtPath(SdfPath("/World/Light"));
            light.CreateAttribute(TfToken("xformOp:scale"), SdfValueTypeNames->Float3).Set(GfVec3f(2.0f, 1.0f, 2.0f));
            light.GetAttribute(TfToken("xformOpOrder"))
                .Set(VtTokenArray{TfToken("xformOp:translate"), TfToken("xformOp:scale")});
        };
        expect("mesh light, normalized, then scaled", quad(up + "        bool inputs:normalize = 1\n"),
               strip(0.25, 2.0 * x0, 2.0 * (x0 + 1.0), 2.0));
        gEdit = nullptr;
    }

    // A rect light with a texture gives its colour times the texture's, at each point of it. UsdLux has
    // the image's first texel, its top left one, at the light's (+X, +Y) and its last at (-X, -Y), so
    // that it reads from where the light shines to; RenderMan renders it so. Under the light as it
    // faces down here, its +X is the scene's and its +Y the scene's -Z.
    {
        const std::string even = "light_test_even.hdr", left = "light_test_left.hdr", top = "light_test_top.hdr";
        writeQuarters(even, [](bool, bool) { return 0.25; });
        writeQuarters(left, [](bool isLeft, bool) { return isLeft ? 1.0 : 0.0; });
        writeQuarters(top, [](bool, bool isTop) { return isTop ? 1.0 : 0.0; });
        // A 2 x 2 light at the height whose centre is at (x, z).
        const auto light = [&](const std::string& texture, double x, double z, const std::string& more = "") {
            return "    def RectLight \"Light\"\n    {\n        float inputs:width = 2\n        float inputs:height = 2\n" +
                   (texture.empty() ? std::string() : "        asset inputs:texture:file = @" + texture + "@\n") + more +
                   "        double3 xformOp:translate = (" + std::to_string(x) + ", " + std::to_string(H) + ", " +
                   std::to_string(z) + ")\n        float xformOp:rotateX = -90\n"
                   "        uniform token[] xformOpOrder = [\"xformOp:translate\", \"xformOp:rotateX\"]\n    }";
        };
        // The irradiance at the origin from a strip of radiance L at the height, from `from` to `to`
        // along one axis and 2 deep about the other.
        const auto strip = [&](double L, double from, double to) {
            return 2.0 * kPi * L * (cornerFormFactor(to / H, 1.0 / H) - cornerFormFactor(from / H, 1.0 / H));
        };
        expect("rect, even texture", light(even, 0.0, 0.0), rectIrradiance(0.25, 2.0, 2.0, H));
        expectRough("rect, even texture", light(even, 0.0, 0.0), rectIrradiance(0.25, 2.0, 2.0, H));
        expectGuided("rect, even texture", light(even, 0.0, 0.0), rectIrradiance(0.25, 2.0, 2.0, H));
        expect("rect, texture, colour and intensity",
               light(even, 0.0, 0.0, "        float inputs:intensity = 8\n        color3f inputs:color = (0.5, 1, 1)\n"),
               rectIrradiance(8.0 * 0.5 * 0.25, 2.0, 2.0, H));
        // By its area, not by what its texture leaves of it.
        expect("rect, texture, normalized", light(even, 0.0, 0.0, "        bool inputs:normalize = 1\n"),
               rectIrradiance(0.25 / 4.0, 2.0, 2.0, H));
        // The image's left half is the light's +X half: with the light from x = 0 to 2, the far one.
        expect("rect, left half of its texture", light(left, 1.0, 0.0), strip(1.0, 1.0, 2.0));
        expectRough("rect, left half of its texture", light(left, 1.0, 0.0), strip(1.0, 1.0, 2.0));
        // And from x = -2 to 0, the near one.
        expect("rect, left half, from the other side", light(left, -1.0, 0.0), strip(1.0, 0.0, 1.0));
        // The image's top half is the light's +Y half, the scene's -Z: with the light from z = 0 to 2,
        // the near one.
        expect("rect, top half of its texture", light(top, 0.0, 1.0), strip(1.0, 0.0, 1.0));
        expectRough("rect, top half of its texture", light(top, 0.0, 1.0), strip(1.0, 0.0, 1.0));
        expect("rect, top half, from the other side", light(top, 0.0, -1.0), strip(1.0, 1.0, 2.0));
        // A texture that is not there leaves the light its colour.
        expect("rect, texture not found", light("light_test_none.hdr", 0.0, 0.0), rectIrradiance(1.0, 2.0, 2.0, H));
        // Two of them by a point instancer, the second turned half round about the scene's Y: its
        // +X is the scene's -X then, and its bright half the far one again.
        expect("rect, textured, of a point instancer",
               "    def PointInstancer \"Lights\"\n    {\n        int[] protoIndices = [0, 0]\n"
               "        point3f[] positions = [(1, 0, 0), (-1, 0, 0)]\n"
               "        quath[] orientations = [(1, 0, 0, 0), (0, 0, 1, 0)]\n"
               "        rel prototypes = </World/Lights/Light>\n" + light(left, 0.0, 0.0) + "\n    }",
               2.0 * strip(1.0, 1.0, 2.0));
        // Its texture set once it has an image: the scene is read again.
        gEdit = [&](const UsdStageRefPtr& stage) {
            stage->GetPrimAtPath(SdfPath("/World/Light"))
                .CreateAttribute(TfToken("inputs:texture:file"), SdfValueTypeNames->Asset)
                .Set(SdfAssetPath(left));
        };
        expect("rect, texture set later", light("", 1.0, 0.0), strip(1.0, 1.0, 2.0));
        gEdit = nullptr;
    }

    // Colour spaces. A light's colour is in the colour space of its attribute, of its prim or of
    // the nearest prim above that says one (UsdColorSpaceAPI), and in linear Rec.709 where none does;
    // the image is in the rendering colour space. So are the textures of lights. The colour of a
    // temperature is one of linear Rec.709 always. The matrices are the published ones between
    // Rec.709 and ACEScg (AP1), with the white of each kept.
    {
        const Rgb c = {{1.0, 0.2, 0.1}};
        const std::string color = "        color3f inputs:color = (1, 0.2, 0.1)";
        const std::string inAp1 = " (\n            colorSpace = \"lin_ap1_scene\"\n        )\n";
        const double E = rectIrradiance(1.0, 1.0, 1.0, H);
        expectColor("rect, colour as it is", "", downLight("RectLight", color + "\n"), E, c);
        expectColor("rect, Rec.709 colour in ACEScg", "lin_ap1_scene", downLight("RectLight", color + "\n"), E,
                    times(toAp1, c));
        expectColor("rect, ACEScg colour in ACEScg", "lin_ap1_scene", downLight("RectLight", color + inAp1), E, c);
        expectColor("rect, ACEScg colour in Rec.709", "", downLight("RectLight", color + inAp1), E, times(fromAp1, c));
        expectColor("rect, ACEScg colour, by another name", "",
                    downLight("RectLight", color + " (\n            colorSpace = \"acescg\"\n        )\n"), E,
                    times(fromAp1, c));
        // An encoded colour: sRGB's half is 0.214 of linear light.
        const double half = std::pow((0.5 + 0.055) / 1.055, 2.4);
        expectColor("rect, sRGB colour", "",
                    downLight("RectLight", "        color3f inputs:color = (0.5, 0.5, 0.5) (\n"
                                           "            colorSpace = \"srgb_rec709_scene\"\n        )\n"),
                    E, {{half, half, half}});
        // The colour space of the prim, and of a prim above it.
        const std::string placed = "        double3 xformOp:translate = (0, " + std::to_string(H) +
                                   ", 0)\n        float xformOp:rotateX = -90\n"
                                   "        uniform token[] xformOpOrder = [\"xformOp:translate\", \"xformOp:rotateX\"]\n";
        const std::string api = " (\n        prepend apiSchemas = [\"ColorSpaceAPI\"]\n    )\n    {\n"
                                "        uniform token colorSpace:name = \"lin_ap1_scene\"\n";
        expectColor("rect, its prim's colour space", "",
                    "    def RectLight \"Light\"" + api + color + "\n" + placed + "    }", E, times(fromAp1, c));
        expectColor("rect, the colour space of a prim above", "",
                    "    def Scope \"Group\"" + api + "        def RectLight \"Light\"\n        {\n" + color + "\n" +
                        placed + "        }\n    }",
                    E, times(fromAp1, c));
        // The attribute's own before the prim's.
        expectColor("rect, its colour's before its prim's", "",
                    "    def RectLight \"Light\"" + api + color +
                        " (\n            colorSpace = \"lin_rec709_scene\"\n        )\n" + placed + "    }",
                    E, c);
        // UsdLuxBlackbodyTemperatureAsRgb(3000): a colour of linear Rec.709, whatever the light's is in.
        const Rgb warm = {{1.7710284, 0.84429353, 0.27203175}};
        const std::string temperature =
            "        bool inputs:enableColorTemperature = 1\n        float inputs:colorTemperature = 3000\n";
        expectColor("rect, 3000 K", "", downLight("RectLight", temperature), E, warm);
        expectColor("rect, 3000 K in ACEScg", "lin_ap1_scene", downLight("RectLight", temperature), E,
                    times(toAp1, warm));
        {
            const Rgb a = times(toAp1, warm);
            expectColor("rect, 3000 K and an ACEScg colour in ACEScg", "lin_ap1_scene",
                        downLight("RectLight", color + inAp1 + temperature), E,
                        {{c.v[0] * a.v[0], c.v[1] * a.v[1], c.v[2] * a.v[2]}});
        }
        // Other lights: a dome of one colour, which gives irradiance pi of its radiance, a sphere, and a
        // mesh light beside the point, where the camera does not see it.
        expectColor("dome, ACEScg colour in Rec.709", "",
                    "    def DomeLight \"Light\"\n    {\n" + color + inAp1 + "    }", kPi, times(fromAp1, c));
        expectColor("sphere, Rec.709 colour in ACEScg", "lin_ap1_scene",
                    downLight("SphereLight", color + "\n        float inputs:radius = 0.1\n"),
                    kPi * 0.01 / (H * H), times(toAp1, c));
        expectColor("mesh light, ACEScg colour in Rec.709", "",
                    "    def Mesh \"Light\" (\n        prepend apiSchemas = [\"MeshLightAPI\"]\n    )\n    {\n"
                    "        int[] faceVertexCounts = [4]\n        int[] faceVertexIndices = [0, 1, 2, 3]\n"
                    "        point3f[] points = [(0.25, 0, -0.5), (1.25, 0, -0.5), (1.25, 0, 0.5), (0.25, 0, 0.5)]\n"
                    "        uniform token subdivisionScheme = \"none\"\n" + color + inAp1 +
                        "        double3 xformOp:translate = (0, " + std::to_string(H) +
                        ", 0)\n        uniform token[] xformOpOrder = [\"xformOp:translate\"]\n    }",
                    2.0 * kPi * (cornerFormFactor(1.25 / H, 0.5 / H) - cornerFormFactor(0.25 / H, 0.5 / H)),
                    times(fromAp1, c));
        // Textures of one colour, on a rect light and on a dome. A float image that says nothing is
        // linear Rec.709.
        const Rgb tint = {{0.5, 0.125, 0.0625}};
        const std::string image = "light_test_tint.hdr";
        writeColor(image, tint);
        const std::string file = "        asset inputs:texture:file = @" + image + "@";
        expectColor("rect, texture as it is", "", downLight("RectLight", file + "\n"), E, tint);
        expectColor("rect, Rec.709 texture in ACEScg", "lin_ap1_scene", downLight("RectLight", file + "\n"), E,
                    times(toAp1, tint));
        expectColor("rect, ACEScg texture in ACEScg", "lin_ap1_scene", downLight("RectLight", file + inAp1), E, tint);
        expectColor("rect, ACEScg texture in Rec.709", "", downLight("RectLight", file + inAp1), E,
                    times(fromAp1, tint));
        expectColor("dome, ACEScg texture in Rec.709", "",
                    "    def DomeLight \"Light\"\n    {\n" + file + inAp1 + "    }", kPi, times(fromAp1, tint));
        expectColor("dome, ACEScg texture in ACEScg", "lin_ap1_scene",
                    "    def DomeLight \"Light\"\n    {\n" + file + inAp1 + "    }", kPi, tint);
        // The colour space of a colour said once there is an image.
        gEdit = [](const UsdStageRefPtr& stage) {
            stage->GetPrimAtPath(SdfPath("/World/Light"))
                .GetAttribute(TfToken("inputs:color"))
                .SetColorSpace(TfToken("lin_ap1_scene"));
        };
        expectColor("rect, colour space said later", "", downLight("RectLight", color + "\n"), E, times(fromAp1, c));
        gEdit = nullptr;
    }

    // Shadow controls (UsdLux's ShadowAPI), which are not physical. The point light and the blocker
    // of the shadow linking cases: the blocker is halfway, sqrt(2) from the point on the plane.
    {
        const std::string blocker =
            "\n    def Mesh \"Blocker\"\n    {\n"
            "        int[] faceVertexCounts = [4]\n        int[] faceVertexIndices = [0, 1, 2, 3]\n"
            "        point3f[] points = [(-1.2, 1, -0.2), (-0.8, 1, -0.2), (-0.8, 1, 0.2), (-1.2, 1, 0.2)]\n    }";
        const auto point = [&](const std::string& inputs) {
            return "    def SphereLight \"Light\"\n    {\n        float inputs:radius = 0\n" + inputs +
                   "        double3 xformOp:translate = (-2, " + std::to_string(H) + ", 0)\n"
                   "        uniform token[] xformOpOrder = [\"xformOp:translate\"]\n    }";
        };
        const double d = std::sqrt(4.0 + H * H), one = H / (d * d * d), toBlocker = std::sqrt(2.0);
        const std::string off = "        bool inputs:shadow:enable = 0\n";
        expect("shadows, on", point("        bool inputs:shadow:enable = 1\n") + blocker, 0.0);
        expect("shadows, off", point(off) + blocker, one);
        // No further than a distance from the surface: the blocker is past 1 and within 2.
        expect("shadows, distance 1", point("        float inputs:shadow:distance = 1\n") + blocker, one);
        expect("shadows, distance 2", point("        float inputs:shadow:distance = 2\n") + blocker, 0.0);
        expect("shadows, distance 0", point("        float inputs:shadow:distance = 0\n") + blocker, one);
        // Over the last part of that distance they fade out: here from 1 to 2, by the power of a gamma.
        const double fade = 2.0 - toBlocker;
        const std::string faded = "        float inputs:shadow:distance = 2\n        float inputs:shadow:falloff = 1\n";
        expect("shadows, falloff", point(faded) + blocker, one * (1.0 - fade));
        expect("shadows, falloff gamma 2", point(faded + "        float inputs:shadow:falloffGamma = 2\n") + blocker,
               one * (1.0 - fade * fade));
        expect("shadows, before the falloff",
               point("        float inputs:shadow:distance = 4\n        float inputs:shadow:falloff = 1\n") + blocker, 0.0);
        expect("shadows, falloff without a distance", point("        float inputs:shadow:falloff = 1\n") + blocker, 0.0);
        // A colour: what the light gives where it is shadowed.
        const Rgb c = {{0.25, 0.5, 1.0}};
        const std::string color = "        color3f inputs:shadow:color = (0.25, 0.5, 1)";
        const std::string inAp1 = " (\n            colorSpace = \"lin_ap1_scene\"\n        )\n";
        expectColor("shadows, colour", "", point(color + "\n") + blocker, one, c);
        expectColor("shadows, Rec.709 colour in ACEScg", "lin_ap1_scene", point(color + "\n") + blocker, one,
                    times(toAp1, c));
        expectColor("shadows, ACEScg colour in Rec.709", "", point(color + inAp1) + blocker, one, times(fromAp1, c));
        expect("shadows, colour and off", point(color + "\n" + off) + blocker, one);
        expect("shadows, colour, falloff", point(color + "\n" + faded) + blocker, one * (1.0 - fade + fade * c.v[0]));
        // Behind a cut-out of opacity 0.5.
        const std::string half =
            "\n    def Material \"Half\"\n    {\n"
            "        token outputs:mtlx:surface.connect = </World/Half/Surface.outputs:out>\n"
            "        def Shader \"Surface\"\n        {\n"
            "            uniform token info:id = \"ND_open_pbr_surface_surfaceshader\"\n"
            "            float inputs:geometry_opacity = 0.5\n            token outputs:out\n        }\n    }";
        std::string cutout = blocker;
        cutout.replace(cutout.find("\n    {\n"), 7,
                       " (\n        prepend apiSchemas = [\"MaterialBindingAPI\"]\n    )\n    {\n"
                       "        rel material:binding = </World/Half>\n");
        expect("shadows, colour, cut-out", point(color + "\n") + cutout + half, one * (0.5 + 0.5 * c.v[0]));
        expect("shadows, falloff, cut-out", point(faded) + cutout + half, one * (1.0 - 0.5 * fade));
        expect("shadows, distance 1, cut-out", point("        float inputs:shadow:distance = 1\n") + cutout + half, one);
        // With shadow linking: what is not in the collection does not shadow, whatever the colour.
        expect("shadows, colour, blocker excluded",
               point(color + "\n        rel collection:shadowLink:excludes = </World/Blocker>\n") + blocker, one);
        // Said once there is an image.
        gEdit = [](const UsdStageRefPtr& stage) {
            stage->GetPrimAtPath(SdfPath("/World/Light"))
                .CreateAttribute(TfToken("inputs:shadow:enable"), SdfValueTypeNames->Bool)
                .Set(false);
        };
        expect("shadows, off later", point("") + blocker, one);
        gEdit = [](const UsdStageRefPtr& stage) {
            stage->GetPrimAtPath(SdfPath("/World/Light")).GetAttribute(TfToken("inputs:shadow:enable")).Set(true);
        };
        expect("shadows, on again later", point(off) + blocker, 0.0);
        gEdit = nullptr;

        // A distant light from the same side, 45 degrees off the normal.
        const auto distant = [&](const std::string& inputs) {
            return "    def DistantLight \"Light\"\n    {\n        float inputs:intensity = 1\n" + inputs +
                   "        float xformOp:rotateZ = 45\n        float xformOp:rotateX = -90\n"
                   "        uniform token[] xformOpOrder = [\"xformOp:rotateZ\", \"xformOp:rotateX\"]\n    }";
        };
        const double sun = std::cos(45.0 * kPi / 180.0);
        const std::string sharp = "        float inputs:angle = 0\n", wide = "        float inputs:angle = 5\n";
        expect("shadows, distant", distant(sharp) + blocker, 0.0);
        expect("shadows, distant, off", distant(sharp + off) + blocker, sun);
        expect("shadows, distant, distance 1", distant(sharp + "        float inputs:shadow:distance = 1\n") + blocker,
               sun);
        expect("shadows, distant 5 deg, off", distant(wide + "        bool inputs:normalize = 1\n" + off) + blocker, sun);
        expectGuided("shadows, distant 5 deg, off", distant(wide + "        bool inputs:normalize = 1\n" + off) + blocker,
                     sun);
        expectColor("shadows, distant, colour", "", distant(sharp + color + "\n") + blocker, sun, c);

        // Lights with a size, which the plane's own rays reach as well: a blocker beside the camera's
        // view hides part of them, and of the sky, from the point.
        const std::string beside =
            "\n    def Mesh \"Blocker\"\n    {\n"
            "        int[] faceVertexCounts = [4]\n        int[] faceVertexIndices = [0, 1, 2, 3]\n"
            "        point3f[] points = [(0.15, 1, -0.5), (0.6, 1, -0.5), (0.6, 1, 0.5), (0.15, 1, 0.5)]\n    }";
        const std::string rect = "        float inputs:width = 1\n        float inputs:height = 1\n";
        const double E = rectIrradiance(1.0, 1.0, 1.0, H), ball = kPi * (0.3 / H) * (0.3 / H);
        expect("shadows, rect, off", downLight("RectLight", rect + off) + beside, E);
        expectGuided("shadows, rect, off", downLight("RectLight", rect + off) + beside, E);
        expectRough("shadows, rect, off", downLight("RectLight", rect + off) + beside, E);
        expect("shadows, rect, distance 0.5", downLight("RectLight", rect + "        float inputs:shadow:distance = 0.5\n") + beside, E);
        expect("shadows, rect, white", downLight("RectLight", rect + "        color3f inputs:shadow:color = (1, 1, 1)\n") + beside, E);
        std::string higher = beside;
        higher.replace(higher.find("[(0.15, 1, -0.5)"), std::string("[(0.15, 1, -0.5), (0.6, 1, -0.5), (0.6, 1, 0.5), (0.15, 1, 0.5)]").size(),
                       "[(0.11, 1.5, -0.5), (0.6, 1.5, -0.5), (0.6, 1.5, 0.5), (0.11, 1.5, 0.5)]");
        expect("shadows, sphere, off", downLight("SphereLight", "        float inputs:radius = 0.3\n" + off) + higher, ball);
        expectRough("shadows, sphere, off", downLight("SphereLight", "        float inputs:radius = 0.3\n" + off) + higher,
                    ball);
        expect("shadows, dome, off", "    def DomeLight \"Light\"\n    {\n" + off + "    }" + beside, kPi);
        expectGuided("shadows, dome, off", "    def DomeLight \"Light\"\n    {\n" + off + "    }" + beside, kPi);
        expect("shadows, dome, distance 0.5", "    def DomeLight \"Light\"\n    {\n        float inputs:shadow:distance = 0.5\n    }" + beside, kPi);
        expect("shadows, dome, white", "    def DomeLight \"Light\"\n    {\n        color3f inputs:shadow:color = (1, 1, 1)\n    }" + beside, kPi);
        expect("shadow linking, dome, blocker excluded",
               "    def DomeLight \"Light\"\n    {\n        rel collection:shadowLink:excludes = </World/Blocker>\n    }" + beside,
               kPi);
        // Two lights, one of them without shadows: the other keeps its own.
        expect("shadows, off for one of two",
               point(off) + blocker + "\n" +
                   "    def SphereLight \"Other\"\n    {\n        float inputs:radius = 0\n"
                   "        double3 xformOp:translate = (-4, " + std::to_string(2.0 * H) + ", 0)\n"
                   "        uniform token[] xformOpOrder = [\"xformOp:translate\"]\n    }",
               one);
    }

    pointsAndLines();
    domes();

    std::printf("%s\n", failures ? "lights: FAILED" : "lights: all passed");
    return failures ? 1 : 0;
}

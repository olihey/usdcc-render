// The inside of materials (docs/ARCHITECTURE.md §4.6) against a walk through the same cube in double
// precision, one colour at a time, which shares nothing with the renderer's:
//  - what comes out of a medium in light of 1 from everywhere, thin or dense, absorbing or not, however
//    few bounces a path has: all that happens inside is one of them;
//  - what a light inside gives, dimmed by the medium on the way;
//  - the cubes' surfaces neither reflect nor bend light, so that nothing else is in the image.
#include "viewport.h"

#include <pxr/usd/usdLux/domeLight.h>
#include <pxr/usd/usdLux/sphereLight.h>
#include <pxr/usd/usdShade/material.h>
#include <pxr/usd/usdShade/materialBindingAPI.h>
#include <pxr/usd/usdShade/shader.h>

#include <cstdint>
#include <random>
#include <thread>

#include "platform.h"

namespace {

constexpr double kPi = 3.14159265358979323846;
const GfVec3d kEye(0, 0, 12);
constexpr int kHalf = 4;          // the pixels compared: those within so many of the image's middle
constexpr double kSlope = 0.2;    // of the camera's rays at the image's edge

// Of the cube from -1 to 1, for each colour.
struct Medium
{
    GfVec3d extinction, scattering;
    double anisotropy = 0.0;
};

struct Light
{
    GfVec3d position{0.0};
    double radius = 0.0, radiance = 0.0;  // no light with 0
};

// What the rays of those pixels bring back in one colour, from the dome all around and the light.
double walked(const Medium& m, const Light& light, double dome, int colour)
{
    const double sigma = m.extinction[colour], albedo = sigma > 0.0 ? m.scattering[colour] / sigma : 0.0, g = m.anisotropy;
    constexpr int kThreads = 16, kWalks = 25000;
    std::vector<double> sums(kThreads, 0.0);
    std::vector<std::thread> threads;
    for (int k = 0; k < kThreads; ++k)
        threads.emplace_back([&, k] {
            std::mt19937_64 random(uint64_t(k * 3 + colour + 1));
            std::uniform_real_distribution<double> uniform(0.0, 1.0);
            double sum = 0.0;
            for (int walk = 0; walk < kWalks; ++walk)
            {
                const double across = kSlope * kHalf / (kSize / 2);
                GfVec3d d(across * (2.0 * uniform(random) - 1.0), across * (2.0 * uniform(random) - 1.0), -1.0);
                GfVec3d p = kEye + d * (kEye[2] - 1.0);
                d.Normalize();
                double weight = 1.0;
                for (;;)
                {
                    double out = HUGE_VAL;  // the way to the cube's nearest side
                    for (int a = 0; a < 3; ++a)
                        if (d[a] != 0.0)
                            out = std::min(out, ((d[a] > 0.0 ? 1.0 : -1.0) - p[a]) / d[a]);
                    const double next = sigma > 0.0 ? -std::log(1.0 - uniform(random)) / sigma : HUGE_VAL;
                    if (light.radius > 0.0)
                    {
                        const GfVec3d to = light.position - p;
                        const double along = GfDot(to, d), off = to.GetLengthSq() - along * along;
                        const double half = light.radius * light.radius - off;
                        if (half > 0.0 && along - std::sqrt(half) > 0.0 && along - std::sqrt(half) < std::min(out, next))
                            sum += weight * light.radiance;
                    }
                    if (next >= out)
                    {
                        sum += weight * dome;
                        break;
                    }
                    weight *= albedo;
                    // Roulette by the weight alone.
                    if (weight < 0.1)
                    {
                        if (uniform(random) >= 0.5)
                            break;
                        weight *= 2.0;
                    }
                    if (weight <= 0.0)
                        break;
                    p += d * next;
                    const double s = 2.0 * uniform(random) - 1.0, phi = 2.0 * kPi * uniform(random);
                    const double part = (1.0 - g * g) / (1.0 + g * s);
                    const double c = g == 0.0 ? s : (1.0 + g * g - part * part) / (2.0 * g);
                    const double r = std::sqrt(std::max(0.0, 1.0 - c * c));
                    const GfVec3d u = GfCross(d, std::abs(d[0]) < 0.5 ? GfVec3d(1, 0, 0) : GfVec3d(0, 1, 0)).GetNormalized();
                    d = (d * c + u * (r * std::cos(phi)) + GfCross(d, u) * (r * std::sin(phi))).GetNormalized();
                }
            }
            sums[k] = sum;
        });
    double sum = 0.0;
    for (int k = 0; k < kThreads; ++k)
    {
        threads[k].join();
        sum += sums[k];
    }
    return sum / (double(kThreads) * kWalks);
}

UsdStageRefPtr scene(const Medium& m, const Light& light, double dome)
{
    UsdStageRefPtr stage = UsdStage::CreateInMemory();
    if (dome > 0.0)
        UsdLuxDomeLight::Define(stage, SdfPath("/Dome")).CreateIntensityAttr().Set(float(dome));
    if (light.radius > 0.0)
    {
        UsdLuxSphereLight l = UsdLuxSphereLight::Define(stage, SdfPath("/Light"));
        l.CreateRadiusAttr().Set(float(light.radius));
        l.CreateIntensityAttr().Set(float(light.radiance));
        l.AddTranslateOp().Set(light.position);
    }
    UsdGeomMesh mesh = UsdGeomMesh::Define(stage, SdfPath("/Cube"));
    VtVec3fArray points;
    for (int i = 0; i < 8; ++i)
        points.push_back(GfVec3f(i & 1 ? 1.0f : -1.0f, i & 2 ? 1.0f : -1.0f, i & 4 ? 1.0f : -1.0f));
    mesh.CreatePointsAttr().Set(points);
    mesh.CreateFaceVertexCountsAttr().Set(VtIntArray(6, 4));
    mesh.CreateFaceVertexIndicesAttr().Set(
        VtIntArray{4, 5, 7, 6, 1, 0, 2, 3, 5, 1, 3, 7, 0, 4, 6, 2, 6, 7, 3, 2, 0, 1, 5, 4});
    mesh.CreateSubdivisionSchemeAttr().Set(UsdGeomTokens->none);
    UsdShadeMaterial material = UsdShadeMaterial::Define(stage, SdfPath("/Medium"));
    UsdShadeShader surface = UsdShadeShader::Define(stage, SdfPath("/Medium/Surface"));
    surface.CreateIdAttr().Set(TfToken("ND_open_pbr_surface_surfaceshader"));
    const auto number = [&](const char* name, double v) {
        surface.CreateInput(TfToken(name), SdfValueTypeNames->Float).Set(float(v));
    };
    const auto colour = [&](const char* name, const GfVec3d& v) {
        surface.CreateInput(TfToken(name), SdfValueTypeNames->Color3f).Set(GfVec3f(v));
    };
    number("specular_weight", 0.0);
    number("specular_roughness", 0.0);
    number("specular_ior", 1.0);
    number("transmission_weight", 1.0);
    number("transmission_depth", 1.0);
    colour("transmission_color", GfVec3d(std::exp(-m.extinction[0]), std::exp(-m.extinction[1]), std::exp(-m.extinction[2])));
    colour("transmission_scatter", m.scattering);
    number("transmission_scatter_anisotropy", m.anisotropy);
    material.CreateSurfaceOutput(TfToken("mtlx"))
        .ConnectToSource(surface.CreateOutput(TfToken("out"), SdfValueTypeNames->Token));
    UsdShadeMaterialBindingAPI::Apply(mesh.GetPrim()).Bind(material);
    return stage;
}

void compare(const std::string& what, const Medium& m, const Light& light, double dome, int bounces, double tolerance)
{
    const UsdStageRefPtr stage = scene(m, light, dome);
    Viewport viewport(stage, kEye, 4096);
    UsdGeomCamera camera(stage->GetPrimAtPath(SdfPath("/Camera")));
    camera.CreateFocalLengthAttr().Set(50.0f);
    camera.CreateHorizontalApertureAttr().Set(float(100.0 * kSlope));
    camera.CreateVerticalApertureAttr().Set(float(100.0 * kSlope));
    viewport.set("ucr:maxBounces", VtValue(bounces));
    viewport.set("ucr:clampIndirect", VtValue(0.0f));
    const Image image = viewport.at(0)["color"];
    GfVec3d found(0.0), wanted(0.0);
    for (int y = kSize / 2 - kHalf; y < kSize / 2 + kHalf; ++y)
        for (int x = kSize / 2 - kHalf; x < kSize / 2 + kHalf; ++x)
            for (int c = 0; c < 3; ++c)
                found[c] += image[size_t(y * kSize + x) * 4 + c] / double(4 * kHalf * kHalf);
    bool ok = true;
    for (int c = 0; c < 3; ++c)
    {
        wanted[c] = walked(m, light, dome, c);
        ok = ok && std::abs(found[c] - wanted[c]) <= tolerance;
    }
    char text[240];
    std::snprintf(text, sizeof(text), "%s, %d bounces: %.4f %.4f %.4f, by the walk %.4f %.4f %.4f", what.c_str(), bounces,
                  found[0], found[1], found[2], wanted[0], wanted[1], wanted[2]);
    check(ok, text);
}

}  // namespace

int main()
{
    ucrSetEnv("UCR_VERBOSE", "1");  // before the renderer first asks
    const Medium colours{{3.0, 2.0, 1.0}, {2.7, 1.2, 0.2}};
    const Medium dense{{20.0, 20.0, 20.0}, {20.0, 19.8, 18.0}};
    const Medium forward{{6.0, 4.0, 5.0}, {5.7, 3.2, 5.0}, 0.6};
    compare("a thin medium of three colours", colours, {}, 1.0, 8, 0.01);
    compare("one with no more bounces than the way in and out take", colours, {}, 1.0, 3, 0.01);
    compare("a dense one, white to grey", dense, {}, 1.0, 8, 0.01);
    compare("one that scatters forward", forward, {}, 1.0, 8, 0.01);
    // Beside the camera's ray, so that light gets to it by being scattered alone.
    const Light inside{{0.5, 0.0, 0.0}, 0.3, 4.0};
    compare("a light inside", colours, inside, 0.0, 8, 0.01);
    compare("a light inside a dense one", dense, inside, 0.0, 8, 0.02);
    std::printf("%d failures\n", failures);
    return failures == 0 ? 0 : 1;
}

// Light sampling (kernel/light/light.h) against solid angles in double precision, from lights that
// fill much of the view to ones of 1e-9 sr. Two things for each light:
//   - The mean of 1 / pdf over the samples is the solid angle: with it off, the light is as much too
//     bright or too dark, on every backend alike, so comparing backends does not see it.
//   - A ray along a sampled direction hits the light and gets the pdf the sample had, which multiple
//     importance sampling needs.
#include "kernel/light/light.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr int kLights = 400;  // of each size
constexpr int kSide = 24;     // squared, the samples of each light
int failures = 0;

struct Vec
{
    double x, y, z;
};
Vec operator+(Vec a, Vec b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
Vec operator-(Vec a, Vec b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
Vec operator*(Vec a, double s) { return {a.x * s, a.y * s, a.z * s}; }
double inner(Vec a, Vec b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
Vec outer(Vec a, Vec b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
Vec unit(Vec a) { return a * (1.0 / std::sqrt(inner(a, a))); }
Vec load(const float* v) { return {v[0], v[1], v[2]}; }
void store(Vec a, float* v)
{
    v[0] = float(a.x);
    v[1] = float(a.y);
    v[2] = float(a.z);
}

std::mt19937 gRandom(7);
double uniform(double lo, double hi) { return std::uniform_real_distribution<double>(lo, hi)(gRandom); }
Vec direction()
{
    const double z = uniform(-1.0, 1.0), phi = uniform(0.0, 2.0 * kPi), r = std::sqrt(1.0 - z * z);
    return {r * std::cos(phi), r * std::sin(phi), z};
}

// Of the triangle of three unit vectors.
double triangle(Vec a, Vec b, Vec c)
{
    return 2.0 * std::atan2(std::fabs(inner(a, outer(b - a, c - a))), 1.0 + inner(a, b) + inner(b, c) + inner(c, a));
}

double rectAngle(const UcrLightGpu& light, Vec p)
{
    const Vec u = load(light.axisU) * light.halfU, v = load(light.axisV) * light.halfV, c = load(light.position) - p;
    const Vec a = unit(c - u - v), b = unit(c + u - v), d = unit(c + u + v), e = unit(c - u + v);
    return triangle(a, b, d) + triangle(a, d, e);
}

enum Kind
{
    kRect,
    kSliver,  // a rectangle 30 times as long as wide, seen at a slant
    kSphere,
    kDistant
};

// A light of about the solid angle seen from p, and its true one.
UcrLightGpu makeLight(Kind kind, double angle, Vec p, double* truth)
{
    UcrLightGpu light;
    std::memset(&light, 0, sizeof(light));
    light.radiance[0] = light.radiance[1] = light.radiance[2] = 1.0f;
    light.coneAngle = light.coneSmoothStart = UCR_PI;
    const double distance = uniform(0.5, 30.0);
    const Vec to = direction();
    store(p + to * distance, light.position);
    if (kind == kSphere)
    {
        light.type = UCR_LIGHT_SPHERE;
        const double cosMax = 1.0 - angle / (2.0 * kPi);
        light.halfU = float(distance * std::sqrt((1.0 - cosMax) * (1.0 + cosMax)));
        const Vec c = load(light.position) - p;
        const double sin2 = double(light.halfU) * light.halfU / inner(c, c);
        *truth = 2.0 * kPi * sin2 / (1.0 + std::sqrt(1.0 - sin2));
        return light;
    }
    if (kind == kDistant)
    {
        light.type = UCR_LIGHT_DISTANT;
        store(to, light.normal);
        light.oneMinusCosHalfAngle = float(angle / (2.0 * kPi));
        *truth = 2.0 * kPi * double(light.oneMinusCosHalfAngle);
        return light;
    }
    light.type = UCR_LIGHT_RECT;
    // Facing p, or 75 to 85 degrees from it.
    const Vec side = unit(outer(to, direction()));
    const double slant = kind == kSliver ? uniform(75.0, 85.0) * kPi / 180.0 : uniform(0.0, 60.0) * kPi / 180.0;
    const Vec normal = unit(to * -std::cos(slant) + side * std::sin(slant));
    const Vec u = unit(outer(normal, direction()));
    store(normal, light.normal);
    store(u, light.axisU);
    store(outer(normal, u), light.axisV);
    const double aspect = kind == kSliver ? std::sqrt(30.0) : 1.0;
    const double half = 0.5 * distance * std::sqrt(angle / std::cos(slant));
    light.halfU = float(half * aspect);
    light.halfV = float(half / aspect);
    light.area = 4.0f * light.halfU * light.halfV;
    *truth = rectAngle(light, p);
    return light;
}

void check(Kind kind, const char* name, double angle)
{
    double sum = 0.0, worstMean = 0.0, worstPdf = 0.0;
    long long samples = 0, unusable = 0, missed = 0;
    int lights = 0;
    while (lights < kLights)
    {
        float at[3];
        store({uniform(-5.0, 5.0), uniform(-5.0, 5.0), uniform(-5.0, 5.0)}, at);
        const ucr_float3 p = ucr_make_float3(at[0], at[1], at[2]);
        double truth = 0.0;
        const UcrLightGpu light = makeLight(kind, angle, load(at), &truth);
        ++lights;
        double mean = 0.0;
        for (int i = 0; i < kSide * kSide; ++i)
        {
            const float u0 = float((i % kSide + uniform(0.0, 0.999)) / kSide);
            const float u1 = float((i / kSide + uniform(0.0, 0.999)) / kSide);
            const UcrLightSample s = ucr_light_sample(light, nullptr, p, u0, u1);
            ++samples;
            if (!(s.pdf > 0.0f) || s.delta)
            {
                ++unusable;
                continue;
            }
            mean += 1.0 / (double(s.pdf) * kSide * kSide);
            float t = 0.0f, pdf = 0.0f;
            ucr_float3 radiance;
            const bool hit = kind == kDistant ? ucr_distant_light_hit(light, s.direction, radiance, pdf)
                                              : ucr_light_hit(light, nullptr, p, s.direction, 1e30f, t, radiance, pdf);
            if (!hit)
                ++missed;  // rounding at the very edge
            else
                worstPdf = std::max(worstPdf, std::fabs(double(pdf) / s.pdf - 1.0));
        }
        const double error = mean / truth - 1.0;
        sum += error;
        worstMean = std::max(worstMean, std::fabs(error));
    }
    const double missedShare = double(missed) / double(samples);
    // A sliver sampled over its area has some noise of its own.
    const bool ok = std::fabs(sum / kLights) < 2e-4 && worstMean < (kind == kSliver ? 1e-2 : 1e-3) &&
                    worstPdf < 1e-3 && unusable == 0 && missedShare < 0.01;
    std::printf("%s %-8s %.0e sr: 1 / pdf %+.1e off on average, %.1e at most; %lld samples unusable; as a hit "
                "pdf %.1e off at most, %.2f%% missed\n",
                ok ? "ok  " : "FAIL", name, angle, sum / kLights, worstMean, unusable, worstPdf, 100.0 * missedShare);
    failures += !ok;
}

}  // namespace

int main()
{
    for (const double angle : {1.0, 1e-1, 1e-2, 1e-3, 1.5e-4, 5e-5, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9})
    {
        check(kRect, "rect", angle);
        if (angle < 0.05)
            check(kSliver, "sliver", angle);
        check(kSphere, "sphere", angle);
        check(kDistant, "distant", angle);
    }
    std::printf("light sampling: %s\n", failures ? "FAILED" : "ok");
    return failures ? 1 : 0;
}

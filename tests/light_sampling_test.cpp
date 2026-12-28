// Light sampling (kernel/light/light.h) against solid angles in double precision, from lights that
// fill much of the view to ones of 1e-9 sr. Two things for each light:
//   - The mean of 1 / pdf over the samples is the solid angle: with it off, the light is as much too
//     bright or too dark, on every backend alike, so comparing backends does not see it.
//   - A ray along a sampled direction hits the light and gets the pdf the sample had, which multiple
//     importance sampling needs.
// And the choice of a light (kernel/light/light_tree.h): each is picked as often as the pick says, which is
// what multiple importance sampling works out for it, for scenes on both sides of
// UCR_LIGHTS_WEIGHED_IN_TURN.
#include "core/light_tree.h"
#include "kernel/light/light_tree.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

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

// Emitters of random size and place, some of which light their front alone, and distant lights, seen from random
// points, some of them inside the bounds of a light.
void checkChoice(uint32_t emitters, uint32_t infinite)
{
    constexpr int kScenes = 60, kPicks = 20000;
    double worstShare = 0.0, worstPdf = 0.0, worstSum = 0.0;
    int wrongPairs = 0, unlit = 0;
    for (int scene = 0; scene < kScenes; ++scene)
    {
        std::vector<ucr::LightBounds> bounds(emitters);
        for (ucr::LightBounds& b : bounds)
        {
            const Vec c = direction() * uniform(0.5, 6.0);
            const Vec half = {std::pow(10.0, uniform(-2.0, 0.5)), std::pow(10.0, uniform(-2.0, 0.0)), 0.05};
            store(c - half, b.bboxMin);
            store(c + half, b.bboxMax);
            store(direction(), b.axis);
            const bool front = uniform(0.0, 1.0) < 0.5;
            b.thetaO = front ? 0.0f : float(kPi);
            b.thetaE = float(kPi) / 2.0f;
            b.energy = float(std::pow(10.0, uniform(-1.0, 1.0)));
        }
        const ucr::LightTree tree = ucr::buildLightTree(bounds, emitters);
        std::vector<UcrLightGpu> lights(infinite + emitters);
        std::vector<UcrEmitterGpu> table(emitters);
        for (uint32_t i = 0; i < infinite; ++i)
        {
            lights[i].type = UCR_LIGHT_DISTANT;
            store(direction(), lights[i].normal);
            lights[i].oneMinusCosHalfAngle = 1e-3f;
            lights[i].power = float(uniform(0.01, 0.3));
        }
        for (uint32_t e = 0; e < emitters; ++e)
        {
            table[e].light = infinite + e;
            table[e].trail = tree.trails[e];
        }
        UcrLightPicker picker;
        picker.lights = lights.data();
        picker.nodes = tree.nodes.data();
        picker.emitters = table.data();
        picker.infiniteCount = infinite;
        picker.emitterCount = emitters;
        const Vec at = direction() * uniform(0.0, 5.0), up = direction();
        const ucr_float3 p = ucr_make_float3(float(at.x), float(at.y), float(at.z));
        const ucr_float3 n = ucr_make_float3(float(up.x), float(up.y), float(up.z));
        const bool twoSided = scene % 3 == 2;

        std::vector<double> share(infinite + emitters, 0.0), pdf(infinite + emitters, 0.0);
        double sum = 0.0;
        for (uint32_t l = 0; l < infinite + emitters; ++l)
        {
            pdf[l] = l < infinite ? ucr_infinite_pick_pdf(picker, l, p, n, twoSided)
                                  : ucr_emitter_pick_pdf(picker, l - infinite, p, n, twoSided);
            sum += pdf[l];
        }
        for (int i = 0; i < kPicks; ++i)
        {
            const float u = (float(i) + 0.5f) / float(kPicks);
            const UcrLightPick pick = ucr_pick_light(picker, p, n, twoSided, u);
            if (!(pick.pdf > 0.0f))
                continue;
            share[pick.light] += 1.0 / kPicks;
            worstPdf = std::max(worstPdf, std::fabs(double(pick.pdf) / pdf[pick.light] - 1.0));
            if (twoSided || !ucr_few_emitters(picker))
                continue;
            // Two at once are the two one by one, but where rounding puts the bound between two lights.
            UcrLightPick first, second;
            ucr_pick_two_of_few(picker, p, n, u, first, second);
            wrongPairs += first.light != ucr_pick_light(picker, p, n, false, 0.5f * u).light;
            wrongPairs += second.light != ucr_pick_light(picker, p, n, false, 0.5f + 0.5f * u).light;
        }
        if (sum == 0.0)
        {
            ++unlit;
            continue;
        }
        // The tree can lead to where nothing lights the point; those picks are none at all.
        double picked = 0.0;
        for (size_t l = 0; l < share.size(); ++l)
        {
            worstShare = std::max(worstShare, std::fabs(share[l] - pdf[l]));
            picked += share[l];
        }
        worstSum = std::max(worstSum, std::fabs(picked - sum));
        if (ucr_few_emitters(picker))
            worstSum = std::max(worstSum, std::fabs(sum - 1.0));
    }
    // On its way down the tree a pick has the right child's share as 1 less the left one's, which is short of
    // digits where the left has nearly all.
    const bool few = emitters >= UCR_LIGHTS_WEIGHED_FROM && emitters <= UCR_LIGHTS_WEIGHED_IN_TURN;
    const bool ok = worstShare < 2e-3 && worstPdf < (few ? 1e-6 : 1e-3) && worstSum < 2e-3 && wrongPairs <= kScenes &&
                    unlit < kScenes / 2;
    std::printf("%s a choice of %u emitters and %u distant lights: picked %.1e off their pdf at most, which is %.1e off "
                "that of a hit; %.1e off in all; %d of the pairs others than one by one; %d points unlit\n",
                ok ? "ok  " : "FAIL", emitters, infinite, worstShare, worstPdf, worstSum, wrongPairs, unlit);
    failures += !ok;
}

}  // namespace

int main()
{
    for (const uint32_t emitters : {1u, 2u, 3u, 5u, 8u, 9u, 40u})
        for (const uint32_t infinite : {0u, 2u})
            checkChoice(emitters, infinite);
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

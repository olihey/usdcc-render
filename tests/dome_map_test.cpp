// The importance map of a dome's texture (core/dome_map.h) and how the kernels sample it
// (kernel/light/dome.h):
//   - The curve goes through every texel once, and its CDF from 0 to 1.
//   - A sample is in the step a search of the whole CDF finds, to the bit: at random numbers, at the CDF's
//     own values and the floats next to them, and where the parts of [0, 1) begin and end.
//   - No sample is in a texel that is black.
//   - Its pdf is the one a ray along its direction gets, which multiple importance sampling needs, and
//     the mean of radiance / pdf is the light that comes from the sky.
#include "core/dome_map.h"
#include "kernel/light/dome.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <random>
#include <vector>

namespace {

int failures = 0;

// Notes where it is read.
struct Textures
{
    float s = 0.0f, t = 0.0f;
    bool sample(uint32_t, float s_, float t_, uint32_t, uint32_t, float* c)
    {
        s = s_;
        t = t_;
        c[0] = c[1] = c[2] = c[3] = 1.0f;
        return true;
    }
};

void check(const char* name, int w, int h, const std::function<double(int, int)>& weightOf)
{
    const size_t count = size_t(w) * h;
    std::vector<double> weight(count);
    for (size_t i = 0; i < count; ++i)
        weight[i] = weightOf(int(i % w), int(i / w));
    const ucr::DomeMap map = ucr::buildDomeMap(weight, w, h);

    // Behind other lights' data, as in a scene.
    std::vector<float> data(8, -1.0f);
    UcrLightGpu dome{};
    dome.type = UCR_LIGHT_DOME;
    dome.axisU[0] = dome.axisV[1] = dome.normal[2] = 1.0f;
    dome.radiance[0] = dome.radiance[1] = dome.radiance[2] = 1.0f;
    dome.texture = 0u;
    dome.dataOffset = uint32_t(data.size());
    dome.mapWidth = map.width;
    dome.mapHeight = map.height;
    dome.mapParts = map.parts;
    data.insert(data.end(), map.data.begin(), map.data.end());

    const float* steps = map.data.data() + (count + 3) / 4 * 4;
    bool curve = int(map.width) == w && int(map.height) == h && steps[0] == 0.0f && steps[4 * count - 3] == 1.0f;
    std::vector<int> visits(count, 0);
    for (size_t i = 0; i < count && curve; ++i)
    {
        const float* step = steps + 4 * i;
        curve = step[1] >= step[0] && (i == 0 || step[0] == step[-3]) && step[2] >= 0.0f && size_t(step[2]) < count &&
                step[3] == map.data[size_t(step[2])] && ++visits[size_t(step[2])] == 1;
    }

    std::vector<float> numbers = {0.0f, 0.99999994f};
    const auto around = [&](float u) {
        for (const float v : {std::nextafter(u, 0.0f), u, std::nextafter(u, 1.0f)})
            if (v >= 0.0f && v < 1.0f)
                numbers.push_back(v);
    };
    for (size_t i = 0; i < count; ++i)
        around(steps[4 * i]);
    for (uint32_t k = 0; k <= map.parts; ++k)
        around(float(k) / float(map.parts));
    std::mt19937 random(7);
    std::uniform_real_distribution<double> uniform(0.0, 1.0);
    for (int i = 0; i < 200000; ++i)
        numbers.push_back(std::min(float(uniform(random)), 0.99999994f));

    long long other = 0, black = 0, pdfOff = 0;
    for (const float u0 : numbers)
    {
        const float u1 = std::min(float(uniform(random)), 0.99999994f);
        Textures textures;
        const UcrLightSample sample = ucr_dome_sample(dome, data.data(), textures, u0, u1);
        size_t lo = 0, hi = count;
        while (lo + 1 < hi)
        {
            const size_t mid = (lo + hi) / 2;
            (steps[4 * mid] <= u0 ? lo : hi) = mid;
        }
        const float from = steps[4 * lo], width = steps[4 * lo + 1] - from;
        const float across = width > 0.0f ? std::min(std::max((u0 - from) / width, 0.0f), 0.99999994f) : 0.5f;
        const size_t texel = size_t(steps[4 * lo + 2]);
        const float s = (float(texel % w) + across) / float(w), t = (float(texel / w) + u1) / float(h);
        other += textures.s != s || textures.t != t;
        black += !(weight[texel] > 0.0);
        // What the map says of where the sample is: the pole apart, never 0. But for rounding: the kernel has
        // the sine of the angle too, and macOS's function for both rounds one cosine in 80 differently.
        const float cosLat = std::cos((t - 0.5f) * UCR_PI);
        const float pdf = ucr_dome_map_pdf(dome, data.data(), s, t, cosLat);
        pdfOff += !(std::fabs(sample.pdf - pdf) <= 5e-7f * pdf) ||
                  (cosLat > 1e-6f && !(sample.pdf > 0.0f) && weight[ucr_dome_texel(dome, s, t)] > 0.0);
        // And of a ray along its direction, away from the edges of texels, which that is rounded across,
        // and from the poles, where a cosine has few digits.
        if (across > 0.05f && across < 0.95f && u1 > 0.05f && u1 < 0.95f && cosLat > 0.02f)
        {
            float seen = 0.0f;
            ucr_dome_eval(dome, data.data(), textures, sample.direction, seen);
            pdfOff += !(std::fabs(seen / sample.pdf - 1.0f) < 1e-3f);
        }
    }

    // The mean of radiance / pdf is the light that comes from the whole sky. Step by step, each counted by
    // its width: random numbers would miss most of the sky where one step has nearly all of them.
    const int rows = count < 100000 ? 64 : 8;
    const auto latitude = [&](double y) { return (y / h - 0.5) * double(UCR_PI); };
    double light = 0.0, sampled = 0.0;
    for (size_t i = 0; i < count; ++i)
    {
        const float from = steps[4 * i], to = steps[4 * i + 1];
        const size_t texel = size_t(steps[4 * i + 2]);
        const double y = double(texel / w), radiance = weight[texel] / std::cos(latitude(y + 0.5));
        light += radiance * 2.0 * UCR_PI / w * (std::sin(latitude(y + 1.0)) - std::sin(latitude(y)));
        for (int k = 0; k < rows && to > from; ++k)
        {
            // In the middle: at a texel's edge the pdf can be its neighbour's, which may be black.
            Textures textures;
            const float u0 = from + 0.5f * (to - from), u1 = (float(k) + 0.5f) / float(rows);
            const float pdf = ucr_dome_sample(dome, data.data(), textures, u0 < to ? u0 : from, u1).pdf;
            if (pdf > 0.0f)
                sampled += double(to - from) / rows * radiance / pdf;
        }
    }
    const double off = sampled / light - 1.0;

    const bool ok = curve && other == 0 && black == 0 && pdfOff == 0 && std::fabs(off) < 5e-4;
    std::printf("%s %-8s %4d x %-3d: the curve is %s; of %zu samples %lld in another step, %lld in black, %lld with "
                "another pdf; light %+.1e off\n",
                ok ? "ok  " : "FAIL", name, w, h, curve ? "whole" : "BROKEN", numbers.size(), other, black, pdfOff, off);
    failures += !ok;
}

}  // namespace

int main()
{
    std::mt19937 random(3);
    std::uniform_real_distribution<double> uniform(0.0, 1.0);
    const int sizes[][2] = {{1, 1}, {2, 1}, {1, 3}, {5, 7}, {16, 8}, {100, 50}, {333, 111}, {1024, 512}};
    for (const auto& size : sizes)
    {
        const int w = size[0], h = size[1];
        const auto row = [&](int y) { return std::cos(((y + 0.5) / h - 0.5) * double(UCR_PI)); };
        check("even", w, h, [&](int, int y) { return row(y); });
        check("varied", w, h, [&](int, int y) { return (0.2 + uniform(random)) * row(y); });
        // A sun: nearly all numbers are in one step, and the rest of the steps in a few parts.
        check("sun", w, h, [&](int x, int y) { return (x == w / 3 && y == h / 2 ? 1e6 : uniform(random)) * row(y); });
        check("holes", w, h, [&](int x, int y) {
            return (x == w - 1 && y == h - 1) || uniform(random) < 0.1 ? uniform(random) * row(y) : 0.0;
        });
    }
    if (ucr::buildDomeMap(std::vector<double>(32, 0.0), 8, 4).width != 0)
    {
        std::printf("FAIL a black image has a map\n");
        ++failures;
    }
    std::printf("dome map: %s\n", failures ? "FAILED" : "ok");
    return failures ? 1 : 0;
}

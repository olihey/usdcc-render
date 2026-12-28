// The parts of the kernels written for a CPU with AVX2 (UCR_CPU_SIMD, kernel/compat/cpu.h) against the code
// every target has: 16-bit floats, texture filtering and the weights of the light tree's nodes. The
// numbers are the same to the bit, on which the CPU backend's images being the same with and without
// AVX2 rests. Compiled with the options of the CPU backend.
#include "device/cpu/cpu_textures.h"
#include "kernel/light/light_tree.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <vector>

#if UCR_CPU_SIMD

namespace {

int failures = 0;
std::mt19937 gRandom(11);
float uniform(float lo, float hi) { return std::uniform_real_distribution<float>(lo, hi)(gRandom); }

void report(const char* what, long long differ, long long of)
{
    std::printf("%s %s: %lld of %lld differ\n", differ ? "FAIL" : "ok  ", what, differ, of);
    failures += differ != 0;
}

bool same(float a, float b) { return std::memcmp(&a, &b, sizeof(a)) == 0; }

void halves()
{
    long long differ = 0;
    for (uint32_t h = 0; h < 65536u; ++h)
    {
        const float ours = ucr_half(uint16_t(h)), theirs = ucr_half_scalar(uint16_t(h));
        differ += !(same(ours, theirs) || (std::isnan(ours) && std::isnan(theirs)));
    }
    report("16-bit floats", differ, 65536);
}

void textures()
{
    using Format = ucr::TextureImage::Format;
    const struct
    {
        const char* name;
        Format format;
        size_t bytes;
        bool half;
    } formats[] = {{"R8", Format::R8, 1, false},
                   {"R8Srgb", Format::R8Srgb, 1, false},
                   {"Rg8", Format::Rg8, 2, false},
                   {"Rgba8", Format::Rgba8, 4, false},
                   {"Rgba8Srgb", Format::Rgba8Srgb, 4, false},
                   {"R16Float", Format::R16Float, 2, true},
                   {"Rg16Float", Format::Rg16Float, 4, true},
                   {"Rgba16Float", Format::Rgba16Float, 8, true},
                   {"Rgba32Float", Format::Rgba32Float, 16, false}};
    const int sizes[][2] = {{1, 1}, {2, 3}, {17, 5}, {64, 64}};
    for (const auto& f : formats)
    {
        long long differ = 0, lookups = 0;
        for (const auto& size : sizes)
        {
            auto pixels = std::make_shared<std::vector<uint8_t>>(size_t(size[0]) * size[1] * f.bytes);
            for (uint8_t& byte : *pixels)
                byte = uint8_t(gRandom());
            if (f.half)
                for (size_t i = 1; i < pixels->size(); i += 2)
                    (*pixels)[i] &= 0xbfu;  // finite
            if (f.format == Format::Rgba32Float)
                for (size_t i = 0; i < pixels->size(); i += 4)
                {
                    const float value = uniform(-10.0f, 1000.0f);
                    std::memcpy(pixels->data() + i, &value, 4);
                }
            ucr::CpuTexture image;
            image.pixels = pixels;
            image.width = size[0];
            image.height = size[1];
            image.format = f.format;
            for (const uint32_t edges : {UCR_ADDRESS_CLAMP, UCR_ADDRESS_PERIODIC, UCR_ADDRESS_MIRROR})
                for (int i = 0; i < 20000; ++i)
                {
                    // Mostly near the image; some far off, and texels' centres and edges.
                    const float reach = i % 10 == 0 ? 1000.0f : 1.5f;
                    float u = uniform(-reach, reach), v = uniform(-reach, reach);
                    if (i % 7 == 0)
                        u = std::floor(u * float(2 * size[0])) / float(2 * size[0]);
                    float ours[4], theirs[4];
                    ucr_texture_bilinear_sse(image, ucr::CpuTexture::srgbTable(), 0, u, v, edges, ours);
                    ucr_texture_bilinear(image, ucr::CpuTexture::srgbTable(), 0, u, v, edges, theirs);
                    ++lookups;
                    differ += !(same(ours[0], theirs[0]) && same(ours[1], theirs[1]) && same(ours[2], theirs[2]) &&
                                same(ours[3], theirs[3]));
                }
        }
        report(f.name, differ, lookups);
    }
}

ucr_float3 direction()
{
    const float z = uniform(-1.0f, 1.0f), phi = uniform(0.0f, 6.2831853f), r = std::sqrt(1.0f - z * z);
    return ucr_make_float3(r * std::cos(phi), r * std::sin(phi), z);
}

void lightTree()
{
    long long differ = 0, weighed = 0, dark = 0, inside = 0;
    for (int k = 0; k < 500000; ++k)
    {
        UcrLightTreeNodeGpu nodes[4];
        std::memset(nodes, 0, sizeof(nodes));
        const ucr_float3 p = ucr_make_float3(uniform(-4.0f, 4.0f), uniform(-4.0f, 4.0f), uniform(-4.0f, 4.0f));
        for (UcrLightTreeNodeGpu& node : nodes)
        {
            const bool here = gRandom() % 50u == 0u;  // the point is the middle of its bounds
            const ucr_float3 centre =
                here ? p : ucr_make_float3(uniform(-4.0f, 4.0f), uniform(-4.0f, 4.0f), uniform(-4.0f, 4.0f));
            const ucr_float3 axis = direction();
            for (int c = 0; c < 3; ++c)
            {
                node.centre[c] = centre[c];
                node.axis[c] = axis[c];
            }
            const float radius = gRandom() % 5u == 0u ? 0.0f : uniform(0.0f, 3.0f);
            node.radius2 = radius * radius;
            node.energy = gRandom() % 10u == 0u ? 0.0f : uniform(0.0f, 100.0f);
            const float spread = gRandom() % 3u == 0u ? 3.14159265f : uniform(0.0f, 3.14159265f);
            node.cosThetaO = std::cos(spread);
            node.sinThetaO = std::sin(spread);
            node.cosThetaE = gRandom() % 2u == 0u ? 0.0f : uniform(-1.0f, 1.0f);
        }
        const bool twoSided = gRandom() % 2u == 0u;
        const ucr_float3 n = gRandom() % 10u == 0u ? ucr_make_float3(0.0f, 0.0f, 0.0f) : direction();
        float ours[4];
        _mm_storeu_ps(ours, ucr_four_importances_sse(nodes[0], nodes[1], nodes[2], nodes[3], p, n, twoSided));
        for (int i = 0; i < 4; ++i)
        {
            const float theirs = ucr_node_importance(nodes[i], p, n, twoSided);
            ++weighed;
            differ += !same(ours[i], theirs);
            dark += theirs == 0.0f;
            const ucr_float3 v =
                ucr_make_float3(nodes[i].centre[0], nodes[i].centre[1], nodes[i].centre[2]) - p;
            inside += dot(v, v) <= nodes[i].radius2;
        }
    }
    report("weights of light tree nodes", differ, weighed);
    // That the nodes are of every sort the function tells apart.
    if (dark < weighed / 20 || dark > weighed * 3 / 4 || inside < weighed / 50)
    {
        std::printf("FAIL the nodes are too alike: %lld dark, %lld around the point\n", dark, inside);
        ++failures;
    }
}

}  // namespace

int main()
{
    halves();
    textures();
    lightTree();
    return failures ? 1 : 0;
}

#else

int main()
{
    std::printf("skipped: not compiled for AVX2 (UCR_CPU_AVX2)\n");
    return 77;
}

#endif

// The smaller levels of a texture (core/mip_chain.cpp) against means worked out here in double precision, one
// level from the one before: every format, sides that are odd and sides of one texel, and an image large
// enough that many threads work on it. A texel may be off by its last digit, where rounding decides; not
// many may.
#include "core/scene.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

using Format = ucr::TextureImage::Format;
int failures = 0;

struct Kind
{
    Format format;
    const char* name;
    int channels;
    int bytes;  // of a channel
    bool srgb;  // but for the fourth channel
};
const Kind kKinds[] = {
    {Format::R8, "R8", 1, 1, false},
    {Format::R8Srgb, "R8Srgb", 1, 1, true},
    {Format::Rg8, "Rg8", 2, 1, false},
    {Format::Rgba8, "Rgba8", 4, 1, false},
    {Format::Rgba8Srgb, "Rgba8Srgb", 4, 1, true},
    {Format::R16Float, "R16Float", 1, 2, false},
    {Format::Rg16Float, "Rg16Float", 2, 2, false},
    {Format::Rgba16Float, "Rgba16Float", 4, 2, false},
    {Format::Rgba32Float, "Rgba32Float", 4, 4, false},
};

uint32_t bitsAt(const Kind& kind, const std::vector<uint8_t>& bytes, size_t value)
{
    uint32_t bits = 0;
    std::memcpy(&bits, bytes.data() + value * size_t(kind.bytes), size_t(kind.bytes));
    return bits;
}

double decode(const Kind& kind, uint32_t bits, int channel)
{
    if (kind.bytes == 2)
        return double(ucr_half(uint16_t(bits)));
    if (kind.bytes == 4)
    {
        float v = 0.0f;
        std::memcpy(&v, &bits, 4);
        return double(v);
    }
    const double c = bits / 255.0;
    if (!kind.srgb || channel == 3)
        return c;
    return c <= 0.04045 ? c / 12.92 : std::pow((c + 0.055) / 1.055, 2.4);
}

// How many steps of the format value is from bits: of 1/255, or of the last digit.
double stepsOff(const Kind& kind, uint32_t bits, int channel, double value)
{
    if (kind.bytes == 1)
    {
        const double c = !kind.srgb || channel == 3 ? value
                         : value <= 0.0031308       ? 12.92 * value
                                                    : 1.055 * std::pow(value, 1.0 / 2.4) - 0.055;
        return std::fabs(c * 255.0 - double(bits));
    }
    const double step = kind.bytes == 2 ? std::ldexp(1.0, -10) : std::ldexp(1.0, -20);
    return std::fabs(value - decode(kind, bits, channel)) / (step * std::max(std::fabs(value), 1.0 / 16384.0));
}

void check(const Kind& kind, int width, int height)
{
    std::mt19937 random(uint32_t(width * 31 + height));
    ucr::TextureImage image;
    image.width = width;
    image.height = height;
    image.format = kind.format;
    const size_t values = size_t(width) * size_t(height) * size_t(kind.channels);
    std::vector<uint8_t> bytes(values * size_t(kind.bytes));
    for (size_t i = 0; i < values; ++i)
    {
        // Halves from 2^-4 to 2^4, floats up to a sun's.
        uint32_t bits = random() & 0xffu;
        if (kind.bytes == 2)
            bits = (11u + random() % 8u) << 10 | (random() & 0x3ffu);
        else if (kind.bytes == 4)
        {
            const float v = std::ldexp(1.0f + float(random() & 0xffffu) / 65536.0f, int(random() % 20u));
            std::memcpy(&bits, &v, 4);
        }
        std::memcpy(bytes.data() + i * size_t(kind.bytes), &bits, size_t(kind.bytes));
    }
    std::vector<double> above(values);
    for (size_t i = 0; i < values; ++i)
        above[i] = decode(kind, bitsAt(kind, bytes, i), int(i % size_t(kind.channels)));
    image.setPixels(std::move(bytes));

    const std::vector<ucr::TextureImage::MipLevel> mips = ucr::buildTextureMipChain(image);
    int w = width, h = height;
    size_t level = 0, texels = 0, rounded = 0, wrong = 0;
    bool shapes = true;
    for (; (w > 1 || h > 1) && shapes; ++level)
    {
        const int nextW = std::max(1, w / 2), nextH = std::max(1, h / 2);
        shapes = level < mips.size() && mips[level].width == nextW && mips[level].height == nextH &&
                 mips[level].pixels.size() == size_t(nextW) * size_t(nextH) * size_t(kind.channels * kind.bytes);
        if (!shapes)
            break;
        std::vector<double> next(size_t(nextW) * size_t(nextH) * size_t(kind.channels));
        for (int y = 0; y < nextH; ++y)
            for (int x = 0; x < nextW; ++x)
                for (int c = 0; c < kind.channels; ++c)
                {
                    double sum = 0.0;
                    for (int dy = 0; dy < 2; ++dy)
                        for (int dx = 0; dx < 2; ++dx)
                            sum += above[(size_t(std::min(2 * y + dy, h - 1)) * size_t(w) +
                                          size_t(std::min(2 * x + dx, w - 1))) * size_t(kind.channels) + size_t(c)];
                    const size_t at = (size_t(y) * size_t(nextW) + size_t(x)) * size_t(kind.channels) + size_t(c);
                    next[at] = 0.25 * sum;
                    const double off = stepsOff(kind, bitsAt(kind, mips[level].pixels, at), c, next[at]);
                    ++texels;
                    rounded += off > 0.501;
                    wrong += !(off < 1.001);
                }
        above = std::move(next);
        w = nextW;
        h = nextH;
    }
    const bool ok = shapes && level == mips.size() && wrong == 0 && double(rounded) <= 1.0 + 1e-3 * double(texels);
    if (!ok || width >= 2048)
        std::printf("%s %-11s %4d x %-4d: %zu levels%s, of %zu values %zu wrong and %zu rounded the other way\n",
                    ok ? "ok  " : "FAIL", kind.name, width, height, mips.size(), shapes ? "" : " (BROKEN)", texels,
                    wrong, rounded);
    failures += !ok;
}

}  // namespace

int main()
{
    const int sizes[][2] = {{1, 1}, {2, 1}, {1, 2}, {3, 1}, {1, 7}, {2, 2}, {5, 3}, {16, 16}, {33, 64}, {641, 359}};
    for (const Kind& kind : kKinds)
        for (const auto& size : sizes)
            check(kind, size[0], size[1]);
    check(kKinds[4], 2048, 1024);
    check(kKinds[7], 4096, 512);
    if (!ucr::buildTextureMipChain(ucr::TextureImage()).empty())
    {
        std::printf("FAIL an image without texels has levels\n");
        ++failures;
    }
    // Levels made ahead are those made when they are asked for, go to the first who asks, and are not kept
    // for other texels.
    {
        ucr::TextureImage image;
        image.width = 37;
        image.height = 20;
        image.format = ucr::TextureImage::Format::Rgba8Srgb;
        const auto texels = [&](int step) {
            std::vector<uint8_t> bytes(size_t(image.width) * size_t(image.height) * 4);
            for (size_t i = 0; i < bytes.size(); ++i)
                bytes[i] = uint8_t(i * size_t(step) >> 3);
            return bytes;
        };
        const auto same = [](const std::vector<ucr::TextureImage::MipLevel>& a,
                             const std::vector<ucr::TextureImage::MipLevel>& b) {
            bool equal = a.size() == b.size();
            for (size_t i = 0; i < a.size() && equal; ++i)
                equal = a[i].width == b[i].width && a[i].height == b[i].height && a[i].pixels == b[i].pixels;
            return equal;
        };
        image.setPixels(texels(7));
        const auto wanted = ucr::buildTextureMipChain(image);
        image.prepareMipChain();
        const auto ahead = ucr::buildTextureMipChain(image), again = ucr::buildTextureMipChain(image);
        image.prepareMipChain();
        image.setPixels(texels(5));
        const bool dropped = !image.takeMipChain();
        if (wanted.empty() || !same(wanted, ahead) || !same(wanted, again) || !dropped)
        {
            std::printf("FAIL levels made ahead\n");
            ++failures;
        }
    }
    std::printf("mip chain: %s\n", failures ? "FAILED" : "ok");
    return failures ? 1 : 0;
}

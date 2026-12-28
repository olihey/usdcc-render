// The smaller levels of a texture. Most of what comes before the first sample of a scene with large textures
// was this on one thread: 2 of 2.8 s for 44 images of 2048 x 2048.
#include "core/scene.h"

#include <tbb/blocked_range.h>
#include <tbb/parallel_for.h>
#include <tbb/task_arena.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <memory>

namespace ucr {
namespace {

float srgbDecodeByte(uint8_t b)
{
    static const std::array<float, 256> table = [] {
        std::array<float, 256> t;
        for (int i = 0; i < 256; ++i)
        {
            const float c = float(i) / 255.0f;
            t[size_t(i)] = c <= 0.04045f ? c / 12.92f : std::pow((c + 0.055f) / 1.055f, 2.4f);
        }
        return t;
    }();
    return table[b];
}

uint8_t srgbEncodeByte(float c)
{
    c = std::clamp(c, 0.0f, 1.0f);
    const float s = c <= 0.0031308f ? 12.92f * c : 1.055f * std::pow(c, 1.0f / 2.4f) - 0.055f;
    return uint8_t(std::clamp(int(std::lround(s * 255.0f)), 0, 255));
}

uint8_t unormEncodeByte(float c)
{
    return uint8_t(std::clamp(int(std::lround(std::clamp(c, 0.0f, 1.0f) * 255.0f)), 0, 255));
}

uint16_t encodeHalf(float v)
{
    uint32_t bits = 0;
    std::memcpy(&bits, &v, 4);
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const int exp = int((bits >> 23) & 0xffu) - 127 + 15;
    const uint32_t mant = bits & 0x7fffffu;
    if (exp <= 0)
    {
        if (exp < -10)
            return uint16_t(sign);
        const uint32_t m = (mant | 0x800000u) >> (1 - exp);
        return uint16_t(sign | ((m + 0x1000u) >> 13));
    }
    if (exp >= 31)
        return uint16_t(sign | 0x7bffu);
    // Added, for a mantissa that rounds up to 1 goes on into the exponent.
    return uint16_t(sign | std::min((uint32_t(exp) << 10) + ((mant + 0x1000u) >> 13), 0x7bffu));
}

void readTexelLinear(TextureImage::Format fmt, const uint8_t* bytes, size_t idx, float out[4])
{
    out[0] = out[1] = out[2] = 0.0f;
    out[3] = 1.0f;
    auto halfAt = [&](size_t i) {
        uint16_t h;
        std::memcpy(&h, bytes + i * 2, 2);
        return ucr_half(h);
    };
    switch (fmt)
    {
    case TextureImage::Format::R8: out[0] = float(bytes[idx]) / 255.0f; break;
    case TextureImage::Format::R8Srgb: out[0] = srgbDecodeByte(bytes[idx]); break;
    case TextureImage::Format::Rg8:
        out[0] = float(bytes[idx * 2]) / 255.0f;
        out[1] = float(bytes[idx * 2 + 1]) / 255.0f;
        break;
    case TextureImage::Format::Rgba8:
        for (int c = 0; c < 4; ++c)
            out[c] = float(bytes[idx * 4 + size_t(c)]) / 255.0f;
        break;
    case TextureImage::Format::Rgba8Srgb:
        for (int c = 0; c < 3; ++c)
            out[c] = srgbDecodeByte(bytes[idx * 4 + size_t(c)]);
        out[3] = float(bytes[idx * 4 + 3]) / 255.0f;
        break;
    case TextureImage::Format::R16Float: out[0] = halfAt(idx); break;
    case TextureImage::Format::Rg16Float:
        out[0] = halfAt(idx * 2);
        out[1] = halfAt(idx * 2 + 1);
        break;
    case TextureImage::Format::Rgba16Float:
        for (int c = 0; c < 4; ++c)
            out[c] = halfAt(idx * 4 + size_t(c));
        break;
    case TextureImage::Format::Rgba32Float: std::memcpy(out, bytes + idx * 16, 16); break;
    }
}

void writeTexelLinear(TextureImage::Format fmt, uint8_t* bytes, size_t idx, const float v[4])
{
    auto putHalf = [&](size_t i, float f) {
        const uint16_t h = encodeHalf(f);
        std::memcpy(bytes + i * 2, &h, 2);
    };
    switch (fmt)
    {
    case TextureImage::Format::R8: bytes[idx] = unormEncodeByte(v[0]); break;
    case TextureImage::Format::R8Srgb: bytes[idx] = srgbEncodeByte(v[0]); break;
    case TextureImage::Format::Rg8:
        bytes[idx * 2] = unormEncodeByte(v[0]);
        bytes[idx * 2 + 1] = unormEncodeByte(v[1]);
        break;
    case TextureImage::Format::Rgba8:
        for (int c = 0; c < 4; ++c)
            bytes[idx * 4 + size_t(c)] = unormEncodeByte(v[c]);
        break;
    case TextureImage::Format::Rgba8Srgb:
        for (int c = 0; c < 3; ++c)
            bytes[idx * 4 + size_t(c)] = srgbEncodeByte(v[c]);
        bytes[idx * 4 + 3] = unormEncodeByte(v[3]);
        break;
    case TextureImage::Format::R16Float: putHalf(idx, v[0]); break;
    case TextureImage::Format::Rg16Float:
        putHalf(idx * 2, v[0]);
        putHalf(idx * 2 + 1, v[1]);
        break;
    case TextureImage::Format::Rgba16Float:
        for (int c = 0; c < 4; ++c)
            putHalf(idx * 4 + size_t(c), v[c]);
        break;
    case TextureImage::Format::Rgba32Float: std::memcpy(bytes + idx * 16, v, 16); break;
    }
}

}  // namespace

std::vector<TextureImage::MipLevel> buildTextureMipChain(const TextureImage& image)
{
    if (const auto made = image.takeMipChain())
        return std::move(*made);
    std::vector<TextureImage::MipLevel> mips;
    if (image.width <= 0 || image.height <= 0 || (image.width == 1 && image.height == 1))
        return mips;
    const std::shared_ptr<const std::vector<uint8_t>> base = image.pixels();
    const size_t bpp = image.bytesPerPixel();
    if (!base || base->size() < size_t(image.width) * size_t(image.height) * bpp)
        return mips;

    // Each level is made of the one before it as linear floats, so that the rounding of 8-bit texels does
    // not add up. Of the image itself there is no such copy: it would be 16 bytes a texel, and
    // writing them takes longer than reading a texel where it is needed. Rows in parallel and one image after
    // another, rather than many images with their floats at once.
    std::unique_ptr<float[]> above;
    int aboveW = image.width, aboveH = image.height;
    while (aboveW > 1 || aboveH > 1)
    {
        const int width = std::max(1, aboveW / 2), height = std::max(1, aboveH / 2);
        // Not set to zero first, which would be on one thread.
        std::unique_ptr<float[]> linear(new float[size_t(width) * size_t(height) * 4]);
        TextureImage::MipLevel level;
        level.width = width;
        level.height = height;
        level.pixels.resize(size_t(width) * size_t(height) * bpp);

        const auto row = [&](int y) {
            const size_t row0 = size_t(std::min(2 * y, aboveH - 1)) * size_t(aboveW);
            const size_t row1 = size_t(std::min(2 * y + 1, aboveH - 1)) * size_t(aboveW);
            for (int x = 0; x < width; ++x)
            {
                const size_t x0 = size_t(std::min(2 * x, aboveW - 1)), x1 = size_t(std::min(2 * x + 1, aboveW - 1));
                const size_t from[4] = {row0 + x0, row0 + x1, row1 + x0, row1 + x1};
                float texels[4][4];
                for (int i = 0; i < 4; ++i)
                {
                    if (above)
                        std::memcpy(texels[i], above.get() + from[i] * 4, sizeof(texels[i]));
                    else
                        readTexelLinear(image.format, base->data(), from[i], texels[i]);
                }
                const size_t to = size_t(y) * size_t(width) + size_t(x);
                float* mean = linear.get() + to * 4;
                for (int c = 0; c < 4; ++c)
                    mean[c] = 0.25f * (texels[0][c] + texels[1][c] + texels[2][c] + texels[3][c]);
                writeTexelLinear(image.format, level.pixels.data(), to, mean);
            }
        };
        // As many rows together as are worth handing to a thread.
        const size_t grain = std::max(size_t(1), size_t(4096) / size_t(width));
        tbb::parallel_for(tbb::blocked_range<int>(0, height, grain), [&](const tbb::blocked_range<int>& rows) {
            for (int y = rows.begin(); y != rows.end(); ++y)
                row(y);
        });

        mips.push_back(std::move(level));
        above = std::move(linear);
        aboveW = width;
        aboveH = height;
    }
    return mips;
}

void TextureImage::prepareMipChain() const
{
    if (size_t(width) * size_t(height) > size_t(4096) * 4096)
        return;
    // By itself: a thread that waits for others' rows would begin with another image meanwhile, and another.
    auto made = std::make_unique<std::vector<MipLevel>>();
    tbb::this_task_arena::isolate([&] { *made = buildTextureMipChain(*this); });
    std::lock_guard<std::mutex> lock(_mutex);
    _mips = std::move(made);
}

}  // namespace ucr

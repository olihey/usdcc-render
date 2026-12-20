// Software texture sampling for the CPU backend, shared with tests/texture_parity_test.mm
// so unit tests exercise the exact production sampler against Metal's hardware sampler.
#pragma once

#include "core/scene.h"
#include "kernel/scene/texture_lookup.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

namespace ucr {

// The texels of a texture; UcrTextureGpu::handle is one's index.
struct CpuTexture
{
    std::shared_ptr<const std::vector<uint8_t>> pixels;
    int width = 0;
    int height = 0;
    TextureImage::Format format = TextureImage::Format::Rgba8;
    std::vector<TextureImage::MipLevel> mips;  // levels 1 .. N-1

    int levelCount() const { return 1 + int(mips.size()); }

    // Four floats, as the GPU's formats read: grey as (g, g, g, 1), grey and alpha as (g, g, g, a).
    void fetchFrom(const uint8_t* bytes, int w, int x, int y, float out[4]) const
    {
        static const std::array<float, 256> srgb = [] {
            std::array<float, 256> table;
            for (int i = 0; i < 256; ++i)
            {
                const float c = float(i) / 255.0f;
                table[size_t(i)] = c <= 0.04045f ? c / 12.92f : std::pow((c + 0.055f) / 1.055f, 2.4f);
            }
            return table;
        }();
        const size_t texel = size_t(y) * size_t(w) + size_t(x);
        const auto byte = [&](size_t i) { return float(bytes[i]) / 255.0f; };
        const auto half = [&](size_t i) {
            uint16_t h;
            std::memcpy(&h, bytes + i * 2, 2);
            return ucr_half(h);
        };
        const auto grey = [&](float g, float a) {
            out[0] = out[1] = out[2] = g;
            out[3] = a;
        };
        switch (format)
        {
        case TextureImage::Format::R8: return grey(byte(texel), 1.0f);
        case TextureImage::Format::R8Srgb: return grey(srgb[bytes[texel]], 1.0f);
        case TextureImage::Format::Rg8: return grey(byte(texel * 2), byte(texel * 2 + 1));
        case TextureImage::Format::R16Float: return grey(half(texel), 1.0f);
        case TextureImage::Format::Rg16Float: return grey(half(texel * 2), half(texel * 2 + 1));
        case TextureImage::Format::Rgba8:
            for (size_t c = 0; c < 4; ++c)
                out[c] = byte(texel * 4 + c);
            return;
        case TextureImage::Format::Rgba8Srgb:
            for (size_t c = 0; c < 3; ++c)
                out[c] = srgb[bytes[texel * 4 + c]];
            out[3] = byte(texel * 4 + 3);
            return;
        case TextureImage::Format::Rgba16Float:
            for (size_t c = 0; c < 4; ++c)
                out[c] = half(texel * 4 + c);
            return;
        case TextureImage::Format::Rgba32Float: std::memcpy(out, bytes + texel * 16, 16); return;
        }
    }

    void fetch(int x, int y, float out[4]) const { fetchFrom(pixels->data(), width, x, y, out); }
    void fetchLevel(int level, int x, int y, float out[4]) const
    {
        if (level <= 0 || mips.empty())
            return fetchFrom(pixels->data(), width, x, y, out);
        const TextureImage::MipLevel& m = mips[size_t(std::min(level - 1, int(mips.size()) - 1))];
        fetchFrom(m.pixels.data(), m.width, x, y, out);
    }
    int levelWidth(int level) const
    {
        return (level <= 0 || mips.empty()) ? width : mips[size_t(std::min(level - 1, int(mips.size()) - 1))].width;
    }
    int levelHeight(int level) const
    {
        return (level <= 0 || mips.empty()) ? height : mips[size_t(std::min(level - 1, int(mips.size()) - 1))].height;
    }
};

inline int wrapTexel(int64_t i, int size, uint32_t edges)
{
    if (edges == UCR_ADDRESS_PERIODIC)
        return int((i % size + size) % size);
    if (edges == UCR_ADDRESS_MIRROR)
    {
        const int64_t period = 2 * int64_t(size), m = (i % period + period) % period;
        return int(m < size ? m : period - 1 - m);
    }
    return int(std::min<int64_t>(std::max<int64_t>(i, 0), size - 1));
}

struct CpuTextures
{
    const UcrTextureGpu* table;
    uint32_t count;
    const CpuTexture* images;

    static void bilinearLevel(const CpuTexture& image, int level, float u, float v, uint32_t edges, float out[4])
    {
        const int w = image.levelWidth(level), h = image.levelHeight(level);
        const float x = u * float(w) - 0.5f, y = v * float(h) - 0.5f;
        const float fx = x - std::floor(x), fy = y - std::floor(y);
        const int64_t x0 = int64_t(std::floor(x)), y0 = int64_t(std::floor(y));
        float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int k = 0; k < 4; ++k)
        {
            const int right = k & 1, up = k >> 1;
            float texel[4];
            image.fetchLevel(level, wrapTexel(x0 + right, w, edges), wrapTexel(y0 + up, h, edges), texel);
            const float wt = (right ? fx : 1.0f - fx) * (up ? fy : 1.0f - fy);
            for (int c = 0; c < 4; ++c)
                sum[c] += texel[c] * wt;
        }
        std::copy(sum, sum + 4, out);
    }

    bool sample(uint32_t id, float u, float v, uint32_t addrU, uint32_t addrV,
                ucr_float2 dUvDx, ucr_float2 dUvDy, float lodBias, float* out)
    {
        if (!(std::isfinite(u) && std::isfinite(v)) || !ucr_find_texels(table, count, id, u, v, addrU, addrV))
            return false;
        const uint32_t edges =
            addrU == addrV && (addrU == UCR_ADDRESS_PERIODIC || addrU == UCR_ADDRESS_MIRROR) ? addrU : UCR_ADDRESS_CLAMP;
        if (edges == UCR_ADDRESS_CLAMP)
        {
            u = ucr_wrap(u, addrU);
            v = ucr_wrap(v, addrV);
        }
        const CpuTexture& image = images[table[id].handle];
        const int maxLevel = image.levelCount() - 1;
        float lod = 0.0f;
        if (maxLevel > 0)
        {
            const float fw = float(image.width), fh = float(image.height);
            const float rx = dUvDx.x * fw, ry = dUvDx.y * fh;
            const float sx = dUvDy.x * fw, sy = dUvDy.y * fh;
            const float rho2 = std::max(rx * rx + ry * ry, sx * sx + sy * sy);
            if (rho2 > 0.0f && std::isfinite(rho2))
                lod = std::clamp(0.5f * std::log2(rho2) + lodBias, 0.0f, float(maxLevel));
        }
        const int l0 = std::min(int(std::floor(lod)), maxLevel);
        const int l1 = std::min(l0 + 1, maxLevel);
        const float f = lod - float(l0);
        if (l0 == l1 || f <= 1e-4f)
        {
            bilinearLevel(image, l0, u, v, edges, out);
            return true;
        }
        float c0[4], c1[4];
        bilinearLevel(image, l0, u, v, edges, c0);
        bilinearLevel(image, l1, u, v, edges, c1);
        for (int c = 0; c < 4; ++c)
            out[c] = c0[c] + (c1[c] - c0[c]) * f;
        return true;
    }

    bool sample(uint32_t id, float u, float v, uint32_t addrU, uint32_t addrV, float* out)
    {
        return sample(id, u, v, addrU, addrV, ucr_make_float2(0.0f, 0.0f), ucr_make_float2(0.0f, 0.0f), 0.0f, out);
    }
};

}  // namespace ucr

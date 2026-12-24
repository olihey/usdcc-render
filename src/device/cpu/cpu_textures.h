// Software texture sampling for the CPU backend, shared with tests/texture_parity_test.mm
// so unit tests exercise the exact production sampler against Metal's hardware sampler. The
// filtering itself is kernel/scene/texture_sample.h, which the CUDA backend runs too.
#pragma once

#include "core/scene.h"
#include "kernel/scene/texture_lookup.h"
#include "kernel/scene/texture_sample.h"
#include "kernel/util/bench.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

namespace ucr {

static_assert(uint32_t(TextureImage::Format::R8) == UCR_TEXELS_R8 &&
                  uint32_t(TextureImage::Format::R8Srgb) == UCR_TEXELS_R8_SRGB &&
                  uint32_t(TextureImage::Format::Rg8) == UCR_TEXELS_RG8 &&
                  uint32_t(TextureImage::Format::Rgba8) == UCR_TEXELS_RGBA8 &&
                  uint32_t(TextureImage::Format::Rgba8Srgb) == UCR_TEXELS_RGBA8_SRGB &&
                  uint32_t(TextureImage::Format::R16Float) == UCR_TEXELS_R16_FLOAT &&
                  uint32_t(TextureImage::Format::Rg16Float) == UCR_TEXELS_RG16_FLOAT &&
                  uint32_t(TextureImage::Format::Rgba16Float) == UCR_TEXELS_RGBA16_FLOAT &&
                  uint32_t(TextureImage::Format::Rgba32Float) == UCR_TEXELS_RGBA32_FLOAT,
              "the kernel's texel formats are TextureImage::Format");

// The texels of a texture; UcrTextureGpu::handle is one's index.
struct CpuTexture
{
    std::shared_ptr<const std::vector<uint8_t>> pixels;
    int width = 0;
    int height = 0;
    TextureImage::Format format = TextureImage::Format::Rgba8;
    std::vector<TextureImage::MipLevel> mips;  // levels 1 .. N-1

    int levelCount() const { return 1 + int(mips.size()); }

    // The 256 values of an sRGB byte, decoded.
    static const float* srgbTable()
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
        return srgb.data();
    }

    // The mip chain as kernel/scene/texture_sample.h reads it.
    uint32_t texelFormat() const { return uint32_t(format); }
    const uint8_t* levelTexels(int level) const
    {
        return (level <= 0 || mips.empty()) ? pixels->data()
                                            : mips[size_t(std::min(level - 1, int(mips.size()) - 1))].pixels.data();
    }

    // Four floats, as the GPU's formats read: grey as (g, g, g, 1), grey and alpha as (g, g, g, a).
    void fetchFrom(const uint8_t* bytes, int w, int x, int y, float out[4]) const
    {
        ucr_texel_fetch(uint32_t(format), bytes, srgbTable(), w, x, y, out);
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
    return ucr_wrap_texel(i, size, edges);
}

struct CpuTextures
{
    const UcrTextureGpu* table;
    uint32_t count;
    const CpuTexture* images;
    UcrPathStats* stats = nullptr;  // a benchmark's counts (kernel/util/bench.h)

    static void bilinearLevel(const CpuTexture& image, int level, float u, float v, uint32_t edges, float out[4])
    {
        ucr_texture_bilinear(image, CpuTexture::srgbTable(), level, u, v, edges, out);
    }

    bool sample(uint32_t id, float u, float v, uint32_t addrU, uint32_t addrV,
                ucr_float2 dUvDx, ucr_float2 dUvDy, float lodBias, float* out)
    {
        UCR_STAT(stats, textureLookups);
        return ucr_texture_sample(table, count, images, CpuTexture::srgbTable(), id, u, v, addrU, addrV, dUvDx, dUvDy,
                                  lodBias, out);
    }

    bool sample(uint32_t id, float u, float v, uint32_t addrU, uint32_t addrV, float* out)
    {
        return sample(id, u, v, addrU, addrV, ucr_make_float2(0.0f, 0.0f), ucr_make_float2(0.0f, 0.0f), 0.0f, out);
    }
};

}  // namespace ucr

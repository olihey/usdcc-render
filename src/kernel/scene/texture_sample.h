// Texture filtering in software, for the CPU, which reads texels from plain buffers. As CUDA it is
// tested too (tests/cuda_parity_test.cpp). Metal and OptiX filter in hardware
// (device/metal/metal_textures.h, device/optix/texture_objects.h) and are held to this.
//
// An Image is one texture's mip chain:
//   uint32_t texelFormat()        one of UCR_TEXELS_*
//   int levelCount()
//   int levelWidth(int level), int levelHeight(int level)
//   const uint8_t* levelTexels(int level)
#pragma once

#include "kernel/compat/compat.h"
#include "kernel/scene/texture_lookup.h"

// TextureImage::Format (core/scene.h), in its order.
#define UCR_TEXELS_R8 0u
#define UCR_TEXELS_R8_SRGB 1u
#define UCR_TEXELS_RG8 2u
#define UCR_TEXELS_RGBA8 3u
#define UCR_TEXELS_RGBA8_SRGB 4u
#define UCR_TEXELS_R16_FLOAT 5u
#define UCR_TEXELS_RG16_FLOAT 6u
#define UCR_TEXELS_RGBA16_FLOAT 7u
#define UCR_TEXELS_RGBA32_FLOAT 8u

// A mip chain in buffers, as the CUDA backend has it: levels of one image follow each other.
struct UcrTexelLevel
{
    UCR_PTR(uint8_t) texels;
    int32_t width;
    int32_t height;
};

struct UcrTexelImage
{
    UCR_PTR(UcrTexelLevel) levels;
    uint32_t format;
    int32_t count;

    uint32_t texelFormat() const { return format; }
    int levelCount() const { return count; }
    int levelWidth(int level) const { return levels[level].width; }
    int levelHeight(int level) const { return levels[level].height; }
    const uint8_t* levelTexels(int level) const { return levels[level].texels; }
};

ucr_device_fn float ucr_texel_byte(ucr_global const uint8_t* bytes, size_t i)
{
    return float(bytes[i]) / 255.0f;
}

ucr_device_fn float ucr_texel_half(ucr_global const uint8_t* bytes, size_t i)
{
    uint16_t h;
    memcpy(&h, bytes + i * 2, 2);
    return ucr_half(h);
}

// Four floats, as the GPU's formats read: grey as (g, g, g, 1), grey and alpha as (g, g, g, a).
// srgb is the table of the 256 decoded values, which the host makes.
ucr_device_fn void ucr_texel_fetch(uint32_t format, ucr_global const uint8_t* bytes, ucr_global const float* srgb,
                                   int w, int x, int y, ucr_private float* out)
{
    const size_t texel = size_t(y) * size_t(w) + size_t(x);
    float g = 0.0f, a = 1.0f;
    switch (format)
    {
    case UCR_TEXELS_R8: g = ucr_texel_byte(bytes, texel); break;
    case UCR_TEXELS_R8_SRGB: g = srgb[bytes[texel]]; break;
    case UCR_TEXELS_RG8:
        g = ucr_texel_byte(bytes, texel * 2);
        a = ucr_texel_byte(bytes, texel * 2 + 1);
        break;
    case UCR_TEXELS_R16_FLOAT: g = ucr_texel_half(bytes, texel); break;
    case UCR_TEXELS_RG16_FLOAT:
        g = ucr_texel_half(bytes, texel * 2);
        a = ucr_texel_half(bytes, texel * 2 + 1);
        break;
    case UCR_TEXELS_RGBA8:
        for (size_t c = 0; c < 4; ++c)
            out[c] = ucr_texel_byte(bytes, texel * 4 + c);
        return;
    case UCR_TEXELS_RGBA8_SRGB:
        for (size_t c = 0; c < 3; ++c)
            out[c] = srgb[bytes[texel * 4 + c]];
        out[3] = ucr_texel_byte(bytes, texel * 4 + 3);
        return;
    case UCR_TEXELS_RGBA16_FLOAT:
        for (size_t c = 0; c < 4; ++c)
            out[c] = ucr_texel_half(bytes, texel * 4 + c);
        return;
    case UCR_TEXELS_RGBA32_FLOAT: memcpy(out, bytes + texel * 16, 16); return;
    default: break;
    }
    out[0] = out[1] = out[2] = g;
    out[3] = a;
}

ucr_device_fn int ucr_wrap_texel(int64_t i, int size, uint32_t edges)
{
    if (i >= 0 && i < int64_t(size))
        return int(i);  // as most are: a 64-bit remainder is slow
    if (edges == UCR_ADDRESS_PERIODIC)
        return int((i % size + size) % size);
    if (edges == UCR_ADDRESS_MIRROR)
    {
        const int64_t period = 2 * int64_t(size), m = (i % period + period) % period;
        return int(m < size ? m : period - 1 - m);
    }
    return int(i < 0 ? 0 : (i > size - 1 ? int64_t(size - 1) : i));
}

template <typename Image>
ucr_device_fn void ucr_texture_bilinear(ucr_global const Image& image, ucr_global const float* srgb, int level,
                                        float u, float v, uint32_t edges, ucr_private float* out)
{
    const int w = image.levelWidth(level), h = image.levelHeight(level);
    const float x = u * float(w) - 0.5f, y = v * float(h) - 0.5f;
    const float fx = x - floor(x), fy = y - floor(y);
    const int64_t x0 = int64_t(floor(x)), y0 = int64_t(floor(y));
    float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int k = 0; k < 4; ++k)
    {
        const int right = k & 1, up = k >> 1;
        float texel[4];
        ucr_texel_fetch(image.texelFormat(), image.levelTexels(level), srgb, w, ucr_wrap_texel(x0 + right, w, edges),
                        ucr_wrap_texel(y0 + up, h, edges), texel);
        const float wt = (right ? fx : 1.0f - fx) * (up ? fy : 1.0f - fy);
        for (int c = 0; c < 4; ++c)
            sum[c] += texel[c] * wt;
    }
    for (int c = 0; c < 4; ++c)
        out[c] = sum[c];
}

// The one the CPU backend filters with: the same, but for speed.
#if defined(UCR_TARGET_CPU) && UCR_CPU_SIMD
#include "kernel/scene/texture_sample_sse.h"
#define ucr_texture_filter ucr_texture_bilinear_sse
#else
#define ucr_texture_filter ucr_texture_bilinear
#endif

// Trilinear, the level from the footprint of the coordinate's derivatives; false where the
// material's default value stands in.
template <typename Entry, typename Image>
ucr_device_fn bool ucr_texture_sample(ucr_global const Entry* table, uint32_t count, ucr_global const Image* images,
                                      ucr_global const float* srgb, uint32_t id, float u, float v, uint32_t addrU,
                                      uint32_t addrV, ucr_float2 dUvDx, ucr_float2 dUvDy, float lodBias,
                                      ucr_private float* out)
{
    if (!(isfinite(u) && isfinite(v)) || !ucr_find_texels(table, count, id, u, v, addrU, addrV))
        return false;
    const uint32_t edges =
        addrU == addrV && (addrU == UCR_ADDRESS_PERIODIC || addrU == UCR_ADDRESS_MIRROR) ? addrU : UCR_ADDRESS_CLAMP;
    if (edges == UCR_ADDRESS_CLAMP)
    {
        u = ucr_wrap(u, addrU);
        v = ucr_wrap(v, addrV);
    }
    ucr_global const Image& image = images[table[id].handle];
    const int maxLevel = image.levelCount() - 1;
    float lod = 0.0f;
    if (maxLevel > 0)
    {
        const float fw = float(image.levelWidth(0)), fh = float(image.levelHeight(0));
        const float rx = dUvDx.x * fw, ry = dUvDx.y * fh;
        const float sx = dUvDy.x * fw, sy = dUvDy.y * fh;
        const float alongX = rx * rx + ry * ry, alongY = sx * sx + sy * sy;
        const float rho2 = alongX < alongY ? alongY : alongX;
        if (rho2 > 0.0f && isfinite(rho2))
            lod = clamp(0.5f * log2(rho2) + lodBias, 0.0f, float(maxLevel));
    }
    const int l0 = min(int(floor(lod)), maxLevel);
    const int l1 = min(l0 + 1, maxLevel);
    const float f = lod - float(l0);
    if (l0 == l1 || f <= 1e-4f)
    {
        ucr_texture_filter(image, srgb, l0, u, v, edges, out);
        return true;
    }
    float c0[4], c1[4];
    ucr_texture_filter(image, srgb, l0, u, v, edges, c0);
    ucr_texture_filter(image, srgb, l1, u, v, edges, c1);
    for (int c = 0; c < 4; ++c)
        out[c] = c0[c] + (c1[c] - c0[c]) * f;
    return true;
}

// The Textures of the integrator (kernel/integrator/path_trace.h) over buffers.
struct UcrBufferTextures
{
    UCR_PTR(UcrTextureGpu) table;
    uint32_t count;
    UCR_PTR(UcrTexelImage) images;
    UCR_PTR(float) srgb;

    bool sample(uint32_t id, float u, float v, uint32_t addrU, uint32_t addrV, ucr_float2 dUvDx, ucr_float2 dUvDy,
                float lodBias, ucr_private float* out)
    {
        return ucr_texture_sample(table, count, images, srgb, id, u, v, addrU, addrV, dUvDx, dUvDy, lodBias, out);
    }
    bool sample(uint32_t id, float u, float v, uint32_t addrU, uint32_t addrV, ucr_private float* out)
    {
        return sample(id, u, v, addrU, addrV, ucr_make_float2(0.0f, 0.0f), ucr_make_float2(0.0f, 0.0f), 0.0f, out);
    }
};

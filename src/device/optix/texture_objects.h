// Texture sampling in hardware for the OptiX backend, as device/metal/metal_textures.h has it for Metal and
// shared the same way: tests/cuda_parity_test.cpp holds it to the CPU's (kernel/scene/texture_sample.h).
// The two differ by what the hardware rounds: it blends texels in steps of 1/256.
#pragma once

#include "kernel/scene/texture_lookup.h"

// The samplers of a texture, one for each way of blending texels across its edges.
#define UCR_SAMPLER_CLAMP 0u
#define UCR_SAMPLER_REPEAT 1u
#define UCR_SAMPLER_MIRROR 2u
#define UCR_SAMPLER_COUNT 3u

// The scene's textures: UcrTextureGpu with what sampling one takes in the place of its handle.
struct UcrTextureOptix
{
    uint64_t sampler[UCR_SAMPLER_COUNT];  // CUtexObject
    uint32_t flags;
    uint32_t udimFirst;
    uint32_t udimCount;
    float width, height;  // of the finest level there is
    float maxLevel;
    uint32_t channels;  // of its texels: 1 is grey, 2 grey and alpha
    uint32_t pad0;
};

// Texture lookups with MaterialX's address modes and trilinear mipmapping from ray differentials.
struct UcrOptixTextures
{
    UCR_PTR(UcrTextureOptix) table;
    uint32_t count;

#ifdef UCR_TARGET_CUDA
    bool sample(uint32_t id, float u, float v, uint32_t addrU, uint32_t addrV, ucr_float2 dUvDx, ucr_float2 dUvDy,
                float lodBias, float* out) const
    {
        if (!(isfinite(u) && isfinite(v)) || !ucr_find_texels(table, count, id, u, v, addrU, addrV))
            return false;
        const UcrTextureOptix& texture = table[id];
        float lod = 0.0f;
        if (texture.maxLevel > 0.0f)
        {
            const float rx = dUvDx.x * texture.width, ry = dUvDx.y * texture.height;
            const float sx = dUvDy.x * texture.width, sy = dUvDy.y * texture.height;
            const float rho2 = ucr_max(rx * rx + ry * ry, sx * sx + sy * sy);
            if (rho2 > 0.0f && isfinite(rho2))
                lod = clamp(0.5f * log2(rho2) + lodBias, 0.0f, texture.maxLevel);
        }
        uint32_t sampler = UCR_SAMPLER_CLAMP;
        if (addrU == addrV && addrU == UCR_ADDRESS_PERIODIC)
            sampler = UCR_SAMPLER_REPEAT;
        else if (addrU == addrV && addrU == UCR_ADDRESS_MIRROR)
            sampler = UCR_SAMPLER_MIRROR;
        else
        {
            u = ucr_wrap(u, addrU);
            v = ucr_wrap(v, addrV);
        }
        const float4 c = tex2DLod<float4>(texture.sampler[sampler], u, v, lod);
        // Grey is red alone in the hardware's formats.
        const bool grey = texture.channels < 3u;
        out[0] = c.x;
        out[1] = grey ? c.x : c.y;
        out[2] = grey ? c.x : c.z;
        out[3] = texture.channels == 1u ? 1.0f : texture.channels == 2u ? c.y : c.w;
        return true;
    }
    bool sample(uint32_t id, float u, float v, uint32_t addrU, uint32_t addrV, float* out) const
    {
        return sample(id, u, v, addrU, addrV, ucr_make_float2(0.0f, 0.0f), ucr_make_float2(0.0f, 0.0f), 0.0f, out);
    }
#endif
};

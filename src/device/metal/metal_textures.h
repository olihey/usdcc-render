// Metal texture sampling for the GPU backend, shared with tests/texture_parity_kernel.metal
// so unit tests exercise the exact production hardware sampler against CpuTextures.
#pragma once

#include "kernel/scene/texture_lookup.h"

// The scene's textures: UcrTextureGpu as MSL sees it, the handle being the texture itself.
struct UcrTextureMetal
{
    texture2d<float> texture;
    uint32_t flags;
    uint32_t udimFirst;
    uint32_t udimCount;
    uint32_t pad0;
};

// Texture lookups with MaterialX's address modes. Without ray differentials yet, the finest
// level is sampled; the samples of a pixel filter it.
struct UcrMetalTextures
{
    device const UcrTextureMetal* table;
    uint32_t count;

    bool sample(uint32_t id, float u, float v, uint32_t addrU, uint32_t addrV, thread float* out) thread
    {
        if (!ucr_find_texels(table, count, id, u, v, addrU, addrV))
            return false;
        constexpr sampler repeat(filter::linear, address::repeat);
        constexpr sampler mirror(filter::linear, address::mirrored_repeat);
        constexpr sampler edge(filter::linear, address::clamp_to_edge);
        float4 c;
        if (addrU == addrV && addrU == UCR_ADDRESS_PERIODIC)
            c = table[id].texture.sample(repeat, float2(u, v), level(0.0f));
        else if (addrU == addrV && addrU == UCR_ADDRESS_MIRROR)
            c = table[id].texture.sample(mirror, float2(u, v), level(0.0f));
        else
            c = table[id].texture.sample(edge, float2(ucr_wrap(u, addrU), ucr_wrap(v, addrV)), level(0.0f));
        out[0] = c.x;
        out[1] = c.y;
        out[2] = c.z;
        out[3] = c.w;
        return true;
    }
};

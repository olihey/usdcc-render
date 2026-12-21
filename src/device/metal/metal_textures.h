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

// Texture lookups with MaterialX's address modes and trilinear mipmapping from ray differentials.
struct UcrMetalTextures
{
    device const UcrTextureMetal* table;
    uint32_t count;

    bool sample(uint32_t id, float u, float v, uint32_t addrU, uint32_t addrV,
                float2 dUvDx, float2 dUvDy, float lodBias, thread float* out) thread
    {
        if (!ucr_find_texels(table, count, id, u, v, addrU, addrV))
            return false;
        constexpr sampler repeat(filter::linear, mip_filter::linear, address::repeat);
        constexpr sampler mirror(filter::linear, mip_filter::linear, address::mirrored_repeat);
        constexpr sampler edge(filter::linear, mip_filter::linear, address::clamp_to_edge);
        float lod = 0.0f;
        const uint32_t levels = table[id].texture.get_num_mip_levels();
        if (levels > 1u)
        {
            const float fw = float(table[id].texture.get_width());
            const float fh = float(table[id].texture.get_height());
            const float rx = dUvDx.x * fw, ry = dUvDx.y * fh;
            const float sx = dUvDy.x * fw, sy = dUvDy.y * fh;
            const float rho2 = max(rx * rx + ry * ry, sx * sx + sy * sy);
            if (rho2 > 0.0f && isfinite(rho2))
                lod = clamp(0.5f * log2(rho2) + lodBias, 0.0f, float(levels - 1u));
        }
        float4 c;
        if (addrU == addrV && addrU == UCR_ADDRESS_PERIODIC)
            c = table[id].texture.sample(repeat, float2(u, v), level(lod));
        else if (addrU == addrV && addrU == UCR_ADDRESS_MIRROR)
            c = table[id].texture.sample(mirror, float2(u, v), level(lod));
        else
            c = table[id].texture.sample(edge, float2(ucr_wrap(u, addrU), ucr_wrap(v, addrV)), level(lod));
        out[0] = c.x;
        out[1] = c.y;
        out[2] = c.z;
        out[3] = c.w;
        return true;
    }

    bool sample(uint32_t id, float u, float v, uint32_t addrU, uint32_t addrV, thread float* out) thread
    {
        return sample(id, u, v, addrU, addrV, float2(0.0f), float2(0.0f), 0.0f, out);
    }
};

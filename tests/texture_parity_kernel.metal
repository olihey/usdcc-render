// Compute kernel for tests/texture_parity_test.mm: exercises the exact production
// UcrMetalTextures::sample across all TextureImage::Format types, address modes, UDIMs, and UVs.
#include <metal_stdlib>
using namespace metal;

#include "device/metal/metal_textures.h"

struct TextureSampleJob
{
    uint32_t texId;
    uint32_t addrU;
    uint32_t addrV;
    uint32_t pad0;
    float u;
    float v;
    float dUvDx[2];
    float dUvDy[2];
    float lodBias;
    float pad1;
};

struct TextureSampleResult
{
    float rgba[4];
    uint32_t hit;
    uint32_t pad[3];
};

kernel void ucr_texture_parity_kernel(device const UcrTextureMetal* textureTable [[buffer(0)]],
                                      constant uint32_t& textureCount [[buffer(1)]],
                                      device const TextureSampleJob* jobs [[buffer(2)]],
                                      constant uint32_t& jobCount [[buffer(3)]],
                                      device TextureSampleResult* outResults [[buffer(4)]],
                                      uint gid [[thread_position_in_grid]])
{
    if (gid >= jobCount)
        return;
    const TextureSampleJob job = jobs[gid];
    UcrMetalTextures tex{textureTable, textureCount};
    float rgba[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const bool hit = tex.sample(job.texId, job.u, job.v, job.addrU, job.addrV,
                                float2(job.dUvDx[0], job.dUvDx[1]),
                                float2(job.dUvDy[0], job.dUvDy[1]),
                                job.lodBias, rgba);
    TextureSampleResult res;
    res.hit = hit ? 1u : 0u;
    res.pad[0] = res.pad[1] = res.pad[2] = 0u;
    for (int c = 0; c < 4; ++c)
        res.rgba[c] = rgba[c];
    outResults[gid] = res;
}

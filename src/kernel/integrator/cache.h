// A neural radiance cache (after NRC: Mueller et al. 2021, NVIDIA 2024): a small network, trained
// while it is used, that knows about how much light leaves a point. Interactive paths end at their
// second surface with what it says; one in sixteen goes on and is what it learns from.
#pragma once

#include "kernel/integrator/cache_types.h"

#if defined(__METAL_VERSION__)
constant bool ucr_feature_cache_fc [[function_constant(15)]];
constant bool ucr_feature_cache = is_function_constant_defined(ucr_feature_cache_fc) ? ucr_feature_cache_fc : false;
#else
#define ucr_feature_cache false
#endif

struct UcrCacheView
{
    ucr_global const float* parameters;
    ucr_global UcrCacheSample* samples;
    ucr_float3 eye;
    uint32_t use;
    uint32_t sample;  // where this pixel's goes, if it trains
    bool trains;
};

ucr_device_fn uint32_t ucr_cache_mix(uint32_t h)
{
    h ^= h >> 16;
    h *= 0x7feb352du;
    h ^= h >> 15;
    h *= 0x846ca68bu;
    return h ^ (h >> 16);
}

// The eight cells round p at a level, and their weights. Cells are a few pixels wide at the finest.
ucr_device_fn void ucr_cache_cells(ucr_float3 p, ucr_float3 eye, uint32_t level, ucr_private uint32_t* cells,
                                   ucr_private float* weights)
{
    const float size = exp2(floor(log2(max(length(p - eye), 1e-4f) * 0.03f)) + 2.0f * float(level));
    const ucr_float3 g = p / size;
    const int x = int(floor(g.x)), y = int(floor(g.y)), z = int(floor(g.z));
    const float fx = g.x - floor(g.x), fy = g.y - floor(g.y), fz = g.z - floor(g.z);
    const uint32_t key = ucr_cache_mix(uint32_t(int(log2(size) + 1000.5f)) * 4u + level);
    for (uint32_t k = 0; k < 8u; ++k)
    {
        const uint32_t i = k & 1u, j = (k >> 1u) & 1u, l = k >> 2u;
        const uint32_t h = ucr_cache_mix(uint32_t(x) + i + ucr_cache_mix(uint32_t(y) + j + ucr_cache_mix(uint32_t(z) + l + key)));
        cells[k] = h % UCR_CACHE_CELLS;
        weights[k] = (i ? fx : 1.0f - fx) * (j ? fy : 1.0f - fy) * (l ? fz : 1.0f - fz);
    }
}

ucr_device_fn void ucr_cache_inputs(ucr_global const float* grid, ucr_float3 p, ucr_float3 n, ucr_float3 v,
                                    float roughness, ucr_float3 eye, ucr_private float* x)
{
    for (uint32_t level = 0; level < UCR_CACHE_LEVELS; ++level)
    {
        uint32_t cells[8];
        float weights[8];
        ucr_cache_cells(p, eye, level, cells, weights);
        for (uint32_t f = 0; f < UCR_CACHE_FEATURES; ++f)
        {
            float sum = 0.0f;
            for (uint32_t k = 0; k < 8u; ++k)
                sum += grid[cells[k] * UCR_CACHE_FEATURES + f] * weights[k];
            x[level * UCR_CACHE_FEATURES + f] = sum;
        }
    }
    const uint32_t at = UCR_CACHE_LEVELS * UCR_CACHE_FEATURES;
    x[at] = n.x;
    x[at + 1u] = n.y;
    x[at + 2u] = n.z;
    x[at + 3u] = v.x;
    x[at + 4u] = v.y;
    x[at + 5u] = v.z;
    x[at + 6u] = roughness;
    x[at + 7u] = dot(n, v);
}

// One layer: out = w * in + bias, rows of UCR_CACHE_WIDTH weights and a bias.
ucr_device_fn void ucr_cache_layer(ucr_global const float* w, ucr_private const float* in, uint32_t rows, bool clip,
                                   ucr_private float* out)
{
    for (uint32_t r = 0; r < rows; ++r)
    {
        ucr_global const float* row = w + r * (UCR_CACHE_WIDTH + 1u);
        float sum = row[UCR_CACHE_WIDTH];
        for (uint32_t c = 0; c < UCR_CACHE_WIDTH; ++c)
            sum += row[c] * in[c];
        out[r] = clip && sum < 0.0f ? 0.01f * sum : sum;
    }
}

// The light that leaves p towards v, over the surface's albedo.
ucr_device_fn ucr_float3 ucr_cache_read(ucr_global const float* parameters, ucr_float3 p, ucr_float3 n, ucr_float3 v,
                                        float roughness, ucr_float3 eye)
{
    float a[UCR_CACHE_WIDTH], b[UCR_CACHE_WIDTH], o[3];
    ucr_cache_inputs(parameters, p, n, v, roughness, eye, a);
    ucr_global const float* w = parameters + UCR_CACHE_GRID;
    ucr_cache_layer(w, a, UCR_CACHE_WIDTH, true, b);
    ucr_cache_layer(w + UCR_CACHE_LAYER, b, UCR_CACHE_WIDTH, true, a);
    ucr_cache_layer(w + 2u * UCR_CACHE_LAYER, a, 3u, false, o);
    return ucr_make_float3(exp(clamp(o[0], -12.0f, 8.0f)), exp(clamp(o[1], -12.0f, 8.0f)), exp(clamp(o[2], -12.0f, 8.0f)));
}

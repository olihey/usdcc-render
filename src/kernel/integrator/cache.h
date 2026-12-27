// A neural radiance cache (after NRC: Mueller et al. 2021, NVIDIA 2024): a small network, trained
// while it is used, that knows about how much light leaves a point. Interactive paths end at their
// second surface with what it says; one in sixteen goes on and is what it learns from.
#pragma once

#include "kernel/integrator/cache_types.h"

#if defined(__METAL_VERSION__)
constant bool ucr_feature_cache_fc [[function_constant(15)]];
constant bool ucr_feature_cache = is_function_constant_defined(ucr_feature_cache_fc) ? ucr_feature_cache_fc : false;
#else
#ifndef ucr_feature_cache
#define ucr_feature_cache (scene.cache.parameters != nullptr)
#endif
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

// A thread on its own, where threads have no group that adds up together (the CPU; OptiX, whose
// programs may not use warp functions). Metal's SIMD groups are in device/metal/kernels.metal.
struct UcrCacheAlone
{
    float sum(float v) const { return v; }
    bool first() const { return true; }
};

// The cache learns: a thread takes one sample through the network and back, and adds its gradients
// to cache.gradients. Group adds up those of its threads first (sum, called by every thread of the
// group alike, and first, the one that writes them).
template <typename Group>
ucr_device_fn void ucr_cache_gradient(ucr_constant UcrCacheFrame& cache, uint32_t id, Group group)
{
    const uint32_t W = UCR_CACHE_WIDTH, R = W + 1u;
    ucr_global const UcrCacheSample& sample = cache.samples[min(id, cache.sampleCount - 1u)];
    const bool valid = id < cache.sampleCount && sample.valid > 0.0f;
    if (group.sum(valid ? 1.0f : 0.0f) == 0.0f)
        return;
    const ucr_float3 p = ucr_make_float3(sample.position[0], sample.position[1], sample.position[2]);
    const ucr_float3 n = ucr_make_float3(sample.normal[0], sample.normal[1], sample.normal[2]);
    const ucr_float3 v = ucr_make_float3(sample.view[0], sample.view[1], sample.view[2]);
    const ucr_float3 eye = ucr_make_float3(cache.eye[0], cache.eye[1], cache.eye[2]);
    float a[UCR_CACHE_WIDTH], b[UCR_CACHE_WIDTH], c[UCR_CACHE_WIDTH], o[3];
    for (uint32_t i = 0; i < W; ++i)
        a[i] = 0.0f;
    if (valid)
        ucr_cache_inputs(cache.parameters, p, n, v, sample.roughness, eye, a);
    ucr_global const float* w = cache.parameters + UCR_CACHE_GRID;
    ucr_global float* g = cache.gradients;
    ucr_global float* gw = g + UCR_CACHE_GRID;
    ucr_cache_layer(w, a, W, true, b);
    ucr_cache_layer(w + UCR_CACHE_LAYER, b, W, true, c);
    ucr_cache_layer(w + 2u * UCR_CACHE_LAYER, c, 3u, false, o);

    // Squared error relative to the answer itself, which is right on average.
    float d3[3], d2[UCR_CACHE_WIDTH], d1[UCR_CACHE_WIDTH];
    for (uint32_t k = 0; k < 3u; ++k)
    {
        const float y = exp(clamp(o[k], -12.0f, 8.0f));
        const float e = (y - sample.light[k]) * y / ((y + 0.01f) * (y + 0.01f));
        d3[k] = valid ? clamp(e, -16.0f, 1.0f) : 0.0f;
    }
    for (uint32_t i = 0; i < W; ++i)
    {
        float sum = 0.0f;
        for (uint32_t k = 0; k < 3u; ++k)
            sum += w[2u * UCR_CACHE_LAYER + k * R + i] * d3[k];
        d2[i] = sum * (c[i] < 0.0f ? 0.01f : 1.0f);
    }
    for (uint32_t i = 0; i < W; ++i)
    {
        float sum = 0.0f;
        for (uint32_t k = 0; k < W; ++k)
            sum += w[UCR_CACHE_LAYER + k * R + i] * d2[k];
        d1[i] = sum * (b[i] < 0.0f ? 0.01f : 1.0f);
    }
    // The grid first: after the sums below, behind a return, Metal's compiler left these additions out.
    if (valid)
        for (uint32_t level = 0; level < UCR_CACHE_LEVELS; ++level)
        {
            uint32_t cells[8];
            float weights[8];
            ucr_cache_cells(p, eye, level, cells, weights);
            for (uint32_t f = 0; f < UCR_CACHE_FEATURES; ++f)
            {
                float sum = 0.0f;
                for (uint32_t k = 0; k < W; ++k)
                    sum += w[k * R + level * UCR_CACHE_FEATURES + f] * d1[k];
                for (uint32_t k = 0; k < 8u; ++k)
                    ucr_atomic_add(g + cells[k] * UCR_CACHE_FEATURES + f, sum * weights[k]);
            }
        }
    const bool first = group.first();
    for (uint32_t k = 0; k < 3u; ++k)
        for (uint32_t i = 0; i < R; ++i)
        {
            const float sum = group.sum(d3[k] * (i < W ? c[min(i, W - 1u)] : 1.0f));
            if (first && sum != 0.0f)
                ucr_atomic_add(gw + 2u * UCR_CACHE_LAYER + k * R + i, sum);
        }
    for (uint32_t k = 0; k < W; ++k)
        for (uint32_t i = 0; i < R; ++i)
        {
            const float outer = group.sum(d2[k] * (i < W ? b[min(i, W - 1u)] : 1.0f));
            const float inner = group.sum(d1[k] * (i < W ? a[min(i, W - 1u)] : 1.0f));
            if (first && outer != 0.0f)
                ucr_atomic_add(gw + UCR_CACHE_LAYER + k * R + i, outer);
            if (first && inner != 0.0f)
                ucr_atomic_add(gw + k * R + i, inner);
        }
}

// One step of Adam for parameter id; cells no sample was near stay as they are.
ucr_device_fn void ucr_cache_update(ucr_constant UcrCacheFrame& cache, uint32_t id)
{
    if (id >= UCR_CACHE_PARAMETERS)
        return;
    const float g = cache.gradients[id];
    if (g == 0.0f)
        return;
    cache.gradients[id] = 0.0f;
    if (!ucr_is_finite(ucr_make_float3(g, 0.0f, 0.0f)))
        return;
    const float m = mix(cache.moments[id * 2u], g, 0.1f), s = mix(cache.moments[id * 2u + 1u], g * g, 0.01f);
    cache.moments[id * 2u] = m;
    cache.moments[id * 2u + 1u] = s;
    const float t = float(cache.step + 1u);
    const float rate = id < UCR_CACHE_GRID ? cache.gridRate : cache.networkRate;
    cache.parameters[id] -= rate * (m / (1.0f - pow(0.9f, t))) / (sqrt(s / (1.0f - pow(0.99f, t))) + 1e-8f);
}

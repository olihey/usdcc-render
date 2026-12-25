// Light samples reused between pixels and frames, for the first surface of interactive frames
// (ReSTIR DI: Bitterli et al. 2020, with the weights of Lin et al. 2022; docs/ARCHITECTURE.md §7.2).
//
// A pixel draws a few new samples from the light tree and keeps one by how much light it would
// bring. Then it chooses among that one and those the frame before kept for the same point of the
// surface and for some pixels near it, all in one pass: neighbours are the last frame's too. What is
// kept is a light and two random numbers, not a point on the light, so a sample means the same
// integral at every pixel and no Jacobian is needed.
//
// The reciprocal probabilities are weighted by the pairwise balance heuristic and stay unbiased as
// long as nothing but the camera moves. Shadows are not part of the target: a frame traces one
// shadow ray a pixel, as without reuse. (Forgetting samples that turned out shadowed would make images
// darker, by 13 % in a room with 400 lights.)
#pragma once

#include "kernel/integrator/reuse_types.h"
#include "kernel/light/dome.h"
#include "kernel/light/light.h"
#include "kernel/light/light_tree.h"

#if defined(__METAL_VERSION__)
constant bool ucr_feature_reuse_fc [[function_constant(14)]];
constant bool ucr_feature_reuse = is_function_constant_defined(ucr_feature_reuse_fc) ? ucr_feature_reuse_fc : false;
#else
#ifndef ucr_feature_reuse
#define ucr_feature_reuse (scene.reuse.now != nullptr)
#endif
#endif

struct UcrReuseView
{
    ucr_global UcrReservoir* now;
    ucr_global const UcrReservoir* before;
    ucr_global const UcrInstanceGpu* previousInstances;
    uint32_t history;
    uint32_t candidates;
    uint32_t neighbours;
    float radius;
    float countLimit;
    uint32_t x;
    uint32_t y;
};

ucr_device_fn uint32_t ucr_pack_direction(ucr_float3 d)
{
    const float s = 1.0f / max(fabs(d.x) + fabs(d.y) + fabs(d.z), 1e-20f);
    float x = d.x * s, y = d.y * s;
    if (d.z < 0.0f)
    {
        const float ox = x;
        x = (1.0f - fabs(y)) * (ox >= 0.0f ? 1.0f : -1.0f);
        y = (1.0f - fabs(ox)) * (y >= 0.0f ? 1.0f : -1.0f);
    }
    return uint32_t(clamp(x * 0.5f + 0.5f, 0.0f, 1.0f) * 65535.0f + 0.5f) |
           uint32_t(clamp(y * 0.5f + 0.5f, 0.0f, 1.0f) * 65535.0f + 0.5f) << 16u;
}

ucr_device_fn ucr_float3 ucr_unpack_direction(uint32_t p)
{
    float x = float(p & 0xffffu) / 65535.0f * 2.0f - 1.0f, y = float(p >> 16u) / 65535.0f * 2.0f - 1.0f;
    const float z = 1.0f - fabs(x) - fabs(y);
    if (z < 0.0f)
    {
        const float ox = x;
        x = (1.0f - fabs(y)) * (ox >= 0.0f ? 1.0f : -1.0f);
        y = (1.0f - fabs(ox)) * (y >= 0.0f ? 1.0f : -1.0f);
    }
    return normalize(ucr_make_float3(x, y, z));
}

// The most reservoirs of the frame before that one pixel looks at.
#define UCR_REUSE_MOST 6u

// A point that samples are chosen for.
struct UcrReusePoint
{
    ucr_float3 position;
    ucr_float3 normal;
    ucr_float3 view;
    ucr_float3 eye;  // where it is seen from; of no use to the target
    float diffuse;
    float specular;
    float roughness;
    uint32_t linkMask;
};

ucr_device_fn UcrReusePoint ucr_reuse_point(UcrReservoir r)
{
    UcrReusePoint p;
    p.position = ucr_make_float3(r.position[0], r.position[1], r.position[2]);
    p.normal = ucr_unpack_direction(r.normal);
    p.view = ucr_unpack_direction(r.view);
    p.eye = p.position;
    p.diffuse = r.diffuse;
    p.specular = r.specular;
    p.roughness = r.roughness;
    p.linkMask = r.linkMask;
    return p;
}

// What sampling by is in proportion to: the luminance of the light the sample would reflect, with a
// plain diffuse and a GGX lobe for the surface and without shadows, over the sample's pdf on its
// light. Above 0 wherever the surface itself may reflect any.
ucr_device_fn float ucr_reuse_target(UcrReusePoint p, UcrLightSample ls)
{
    const float cosL = dot(p.normal, ls.direction);
    if (!(ls.pdf > 0.0f) || cosL <= 0.0f)
        return 0.0f;
    const ucr_float3 h = normalize(p.view + ls.direction);
    const float nh = clamp(dot(p.normal, h), 0.0f, 1.0f), lh = max(dot(ls.direction, h), 0.1f);
    const float a = max(p.roughness * p.roughness, 0.01f), a2 = a * a;
    const float d = nh * nh * (a2 - 1.0f) + 1.0f;
    const float glossy = p.specular * a2 / (4.0f * UCR_PI * d * d * lh * lh * (p.roughness + 0.5f));
    return ucr_luminance(ls.radiance) * cosL * (max(p.diffuse, 0.02f) * UCR_INV_PI + glossy) / ls.pdf;
}

// A generator of its own: these numbers are many, and the sampler's dimensions are for the path.
ucr_device_fn float ucr_reuse_random(ucr_private uint32_t& state)
{
    state = state * 747796405u + 2891336453u;
    const uint32_t word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return float(((word >> 22u) ^ word) >> 8u) * (1.0f / 16777216.0f);
}

// What a pixel has chosen.
struct UcrReuseChoice
{
    uint32_t light;  // as UcrReservoir::light
    float u0;
    float u1;
    float weight;
};

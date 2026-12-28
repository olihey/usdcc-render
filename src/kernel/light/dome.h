// Dome lights: a lat-long environment as UsdLux defines it (the OpenEXR convention: +Y up,
// longitude 0 along +Z, pi/2 along +X, the image's left edge at longitude +pi), sampled by an
// importance map of luminance * sin(theta) whose texels are laid out along a Hilbert curve, so a
// one-dimensional sample picks a texel and nearby sample values pick nearby directions
// (docs/ARCHITECTURE.md §7.2). A dome without a texture is a constant colour, sampled uniformly.
#pragma once

#include "kernel/compat/compat.h"
#include "kernel/light/light.h"
#include "kernel/material/material_types.h"
#include "kernel/scene/scene_types.h"
#include "kernel/util/math.h"

// A world direction in the dome's own frame (axisU, axisV, normal are its X, Y, Z).
ucr_device_fn ucr_float3 ucr_dome_local(ucr_in(UcrLightGpu) dome, ucr_float3 d)
{
    return ucr_make_float3(dot(d, ucr_light_vec(dome.axisU)), dot(d, ucr_light_vec(dome.axisV)),
                           dot(d, ucr_light_vec(dome.normal)));
}

// Texture coordinates of a local direction: s across, t up (rows count bottom to top).
ucr_device_fn void ucr_dome_st(ucr_float3 l, ucr_private float& s, ucr_private float& t)
{
    const float lon = atan2(l.x, l.z);
    const float lat = asin(clamp(l.y, -1.0f, 1.0f));
    s = (UCR_PI - lon) * (0.5f * UCR_INV_PI);
    s = s - floor(s);
    t = clamp(0.5f + lat * UCR_INV_PI, 0.0f, 1.0f);
}

ucr_device_fn ucr_float3 ucr_dome_direction(ucr_in(UcrLightGpu) dome, float s, float t)
{
    const float lon = UCR_PI - 2.0f * UCR_PI * s;
    const float lat = (t - 0.5f) * UCR_PI;
    const float c = cos(lat);
    const ucr_float3 l = ucr_make_float3(c * sin(lon), sin(lat), c * cos(lon));
    return ucr_light_vec(dome.axisU) * l.x + ucr_light_vec(dome.axisV) * l.y + ucr_light_vec(dome.normal) * l.z;
}

template <typename Textures>
ucr_device_fn ucr_float3 ucr_dome_radiance_st(ucr_in(UcrLightGpu) dome, ucr_private Textures& textures, float s,
                                              float t)
{
    const ucr_float3 tint = ucr_light_vec(dome.radiance);
    if (!ucr_feature_dome_texture || dome.texture == UCR_LIGHT_NO_TEXTURE)
        return tint;
    float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (!textures.sample(dome.texture, s, t, UCR_ADDRESS_PERIODIC, UCR_ADDRESS_CLAMP, c))
        return tint;
    return tint * ucr_make_float3(c[0], c[1], c[2]);
}

// The texel of the importance map at (s, t).
ucr_device_fn uint32_t ucr_dome_texel(ucr_in(UcrLightGpu) dome, float s, float t)
{
    const uint32_t x = min(uint32_t(s * float(dome.mapWidth)), dome.mapWidth - 1u);
    const uint32_t y = min(uint32_t(t * float(dome.mapHeight)), dome.mapHeight - 1u);
    return y * dome.mapWidth + x;
}

// The solid-angle pdf in a texel of that probability; cosLat is the cosine of the latitude.
ucr_device_fn float ucr_dome_texel_pdf(ucr_in(UcrLightGpu) dome, float probability, float cosLat)
{
    return probability * float(dome.mapWidth * dome.mapHeight) / (2.0f * UCR_PI * UCR_PI * cosLat);
}

// The solid-angle pdf of the importance map at (s, t); cosLat is the cosine of the latitude.
ucr_device_fn float ucr_dome_map_pdf(ucr_in(UcrLightGpu) dome, ucr_global const float* data, float s, float t,
                                     float cosLat)
{
    if (!ucr_feature_dome_texture || dome.texture == UCR_LIGHT_NO_TEXTURE || dome.mapWidth == 0u)
        return 0.25f * UCR_INV_PI;
    if (cosLat <= 1e-6f)
        return 0.0f;
    return ucr_dome_texel_pdf(dome, data[dome.dataOffset + ucr_dome_texel(dome, s, t)], cosLat);
}

// The dome seen along a world direction: radiance, and next event estimation's pdf for it.
template <typename Textures>
ucr_device_fn ucr_float3 ucr_dome_eval(ucr_in(UcrLightGpu) dome, ucr_global const float* data,
                                      ucr_private Textures& textures, ucr_float3 d, ucr_private float& pdf)
{
    const ucr_float3 l = ucr_dome_local(dome, d);
    float s, t;
    ucr_dome_st(l, s, t);
    pdf = ucr_dome_map_pdf(dome, data, s, t, sqrt(max(0.0f, 1.0f - l.y * l.y)));
    return ucr_dome_radiance_st(dome, textures, s, t);
}

template <typename Textures>
ucr_device_fn UcrLightSample ucr_dome_sample(ucr_in(UcrLightGpu) dome, ucr_global const float* data,
                                            ucr_private Textures& textures, float u0, float u1)
{
    UcrLightSample ls;
    ls.distance = UCR_LIGHT_INFINITE;
    ls.delta = false;
    if (!ucr_feature_dome_texture || dome.texture == UCR_LIGHT_NO_TEXTURE || dome.mapWidth == 0u)
    {
        // Uniform over the sphere.
        const float z = 1.0f - 2.0f * u0;
        const float r = sqrt(max(0.0f, 1.0f - z * z));
        const float phi = 2.0f * UCR_PI * u1;
        ls.direction = ucr_make_float3(r * cos(phi), r * sin(phi), z);
        ls.pdf = 0.25f * UCR_INV_PI;
        ls.radiance = ucr_dome_radiance_st(dome, textures, 0.0f, 0.0f);
        return ls;
    }
    // The step of the curve whose CDF interval holds u0; what is left of u0 inside it places
    // the sample across the texel, u1 up it. It is among the steps the part of [0, 1) that u0 is in
    // has, mostly one or two: a search of the whole CDF is 19 reads, each of which waits for the last.
    const uint32_t count = dome.mapWidth * dome.mapHeight;
    ucr_global const float* steps = data + dome.dataOffset + (count + 3u) / 4u * 4u;
    ucr_global const float* starts = steps + 4u * count;
    const uint32_t part = min(uint32_t(u0 * float(dome.mapParts)), dome.mapParts - 1u);
    uint32_t lo = uint32_t(starts[part]), hi = uint32_t(starts[part + 1u]) + 1u;
    while (lo + 1u < hi)
    {
        const uint32_t mid = (lo + hi) >> 1u;
        if (steps[4u * mid] <= u0)
            lo = mid;
        else
            hi = mid;
    }
    const ucr_float4 step = ucr_load_float4(steps + 4u * lo);
    const float width = step.y - step.x;
    const float across = width > 0.0f ? clamp((u0 - step.x) / width, 0.0f, 0.99999994f) : 0.5f;
    const uint32_t texel = uint32_t(step.z);
    const uint32_t x = texel % dome.mapWidth, y = texel / dome.mapWidth;
    const float s = (float(x) + across) / float(dome.mapWidth);
    const float t = (float(y) + u1) / float(dome.mapHeight);
    ls.direction = ucr_dome_direction(dome, s, t);
    const float cosLat = cos((t - 0.5f) * UCR_PI);
    // At a texel's edge (s, t) can round into the next one, whose probability the pdf of a ray that
    // way has.
    ls.pdf = cosLat <= 1e-6f                         ? 0.0f
             : ucr_dome_texel(dome, s, t) == texel ? ucr_dome_texel_pdf(dome, step.w, cosLat)
                                                     : ucr_dome_map_pdf(dome, data, s, t, cosLat);
    ls.radiance = ucr_dome_radiance_st(dome, textures, s, t);
    return ls;
}

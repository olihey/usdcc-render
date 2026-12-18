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
ucr_device_fn ucr_float3 ucr_dome_local(UcrLightGpu dome, ucr_float3 d)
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

ucr_device_fn ucr_float3 ucr_dome_direction(UcrLightGpu dome, float s, float t)
{
    const float lon = UCR_PI - 2.0f * UCR_PI * s;
    const float lat = (t - 0.5f) * UCR_PI;
    const float c = cos(lat);
    const ucr_float3 l = ucr_make_float3(c * sin(lon), sin(lat), c * cos(lon));
    return ucr_light_vec(dome.axisU) * l.x + ucr_light_vec(dome.axisV) * l.y + ucr_light_vec(dome.normal) * l.z;
}

template <typename Textures>
ucr_device_fn ucr_float3 ucr_dome_radiance_st(UcrLightGpu dome, ucr_private Textures& textures, float s, float t)
{
    const ucr_float3 tint = ucr_light_vec(dome.radiance);
    if (!ucr_feature_dome_texture || dome.texture == UCR_LIGHT_NO_TEXTURE)
        return tint;
    float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (!textures.sample(dome.texture, s, t, UCR_ADDRESS_PERIODIC, UCR_ADDRESS_CLAMP, c))
        return tint;
    return tint * ucr_make_float3(c[0], c[1], c[2]);
}

// The solid-angle pdf of the importance map at (s, t); cosLat is the cosine of the latitude.
ucr_device_fn float ucr_dome_map_pdf(UcrLightGpu dome, ucr_global const float* data, float s, float t, float cosLat)
{
    if (!ucr_feature_dome_texture || dome.texture == UCR_LIGHT_NO_TEXTURE || dome.mapWidth == 0u)
        return 0.25f * UCR_INV_PI;
    if (cosLat <= 1e-6f)
        return 0.0f;
    const uint32_t w = dome.mapWidth, h = dome.mapHeight;
    const uint32_t x = min(uint32_t(s * float(w)), w - 1u);
    const uint32_t y = min(uint32_t(t * float(h)), h - 1u);
    const uint32_t count = w * h;
    const float p = data[dome.dataOffset + count + 1u + y * w + x];
    return p * float(count) / (2.0f * UCR_PI * UCR_PI * cosLat);
}

// The dome seen along a world direction: radiance, and next event estimation's pdf for it.
template <typename Textures>
ucr_device_fn ucr_float3 ucr_dome_eval(UcrLightGpu dome, ucr_global const float* data,
                                      ucr_private Textures& textures, ucr_float3 d, ucr_private float& pdf)
{
    const ucr_float3 l = ucr_dome_local(dome, d);
    float s, t;
    ucr_dome_st(l, s, t);
    pdf = ucr_dome_map_pdf(dome, data, s, t, sqrt(max(0.0f, 1.0f - l.y * l.y)));
    return ucr_dome_radiance_st(dome, textures, s, t);
}

template <typename Textures>
ucr_device_fn UcrLightSample ucr_dome_sample(UcrLightGpu dome, ucr_global const float* data,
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
    // the sample across the texel, u1 up it.
    const uint32_t count = dome.mapWidth * dome.mapHeight;
    ucr_global const float* cdf = data + dome.dataOffset;
    uint32_t lo = 0u, hi = count;
    while (lo + 1u < hi)
    {
        const uint32_t mid = (lo + hi) >> 1u;
        if (cdf[mid] <= u0)
            lo = mid;
        else
            hi = mid;
    }
    const float width = cdf[lo + 1u] - cdf[lo];
    const float across = width > 0.0f ? clamp((u0 - cdf[lo]) / width, 0.0f, 0.99999994f) : 0.5f;
    const uint32_t texel = uint32_t(data[dome.dataOffset + 2u * count + 1u + lo]);
    const uint32_t x = texel % dome.mapWidth, y = texel / dome.mapWidth;
    const float s = (float(x) + across) / float(dome.mapWidth);
    const float t = (float(y) + u1) / float(dome.mapHeight);
    ls.direction = ucr_dome_direction(dome, s, t);
    const float cosLat = cos((t - 0.5f) * UCR_PI);
    ls.pdf = ucr_dome_map_pdf(dome, data, s, t, cosLat);
    ls.radiance = ucr_dome_radiance_st(dome, textures, s, t);
    return ls;
}

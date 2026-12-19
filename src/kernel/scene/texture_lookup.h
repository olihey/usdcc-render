// Which texels a texture coordinate means: MaterialX's address modes and UDIM sets, for backends
// whose table has UcrTextureGpu's flags and counts.
#pragma once

#include "kernel/compat/compat.h"
#include "kernel/material/material_types.h"
#include "kernel/scene/scene_types.h"

ucr_device_fn float ucr_wrap(float x, uint32_t mode)
{
    if (mode == UCR_ADDRESS_PERIODIC)
        return x - floor(x);
    if (mode == UCR_ADDRESS_MIRROR)
    {
        const float t = x - 2.0f * floor(0.5f * x);
        return t > 1.0f ? 2.0f - t : t;
    }
    return clamp(x, 0.0f, 1.0f);
}

// The table's entry to read and where in it; false where the material's default value stands in.
// How texels are blended across the edges is left to the backend: where both ways are periodic, or
// both mirrored, as if the image went on there, else clamped, u and v taken through ucr_wrap. (With
// that decided here as well, Metal's path tracer was 4 % slower.)
template <typename Entry>
ucr_device_fn bool ucr_find_texels(ucr_global const Entry* table, uint32_t count, ucr_private uint32_t& id,
                                   ucr_private float& u, ucr_private float& v, ucr_private uint32_t& addrU,
                                   ucr_private uint32_t& addrV)
{
    if (id >= count)
        return false;
    // A UDIM set: the tile under (u, v), sampled at the fraction, edges clamped.
    if ((table[id].flags & UCR_TEXTURE_UDIM) != 0u)
    {
        const float fu = floor(u), fv = floor(v);
        if (fu < 0.0f || fv < 0.0f || fu >= 10.0f)
            return false;
        const uint32_t tile = uint32_t(fu) + 10u * uint32_t(fv);
        if (tile >= table[id].udimCount)
            return false;
        id = table[id].udimFirst + tile;
        u -= fu;
        v -= fv;
        addrU = addrV = UCR_ADDRESS_CLAMP;
        if (id >= count)
            return false;
    }
    if ((table[id].flags & UCR_TEXTURE_LOADED) == 0u)
        return false;
    // Constant: the default value outside the image.
    return !((addrU == UCR_ADDRESS_CONSTANT && (u < 0.0f || u > 1.0f)) ||
             (addrV == UCR_ADDRESS_CONSTANT && (v < 0.0f || v > 1.0f)));
}

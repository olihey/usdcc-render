// Fills the film with one colour, the far depth and no ids. M0's whole image, and later the
// value of pixels whose camera ray misses everything.
#pragma once

#include "kernel/compat/compat.h"
#include "kernel/film/film_types.h"

ucr_device_fn void ucr_film_fill_pixel(ucr_constant UcrFilmFillParams& params,
                                       uint32_t x,
                                       uint32_t y,
                                       ucr_global float* color,
                                       ucr_global float* depth,
                                       ucr_global int32_t* primId)
{
    if (x >= params.width || y >= params.height)
        return;
    const uint32_t pixel = y * params.width + x;
    for (uint32_t c = 0; c < 4; ++c)
        color[pixel * 4 + c] = params.color[c];
    depth[pixel] = UCR_FILM_CLEAR_DEPTH;
    primId[pixel] = UCR_FILM_CLEAR_ID;
}

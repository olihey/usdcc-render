// Metal entry points. The work is in the shared kernel headers; these only map threads to
// pixels and bind buffers. Buffer indices are the argument table's slots in metal_device.mm.
#include "kernel/compat/compat.h"
#include "kernel/film/film_fill.h"

kernel void ucr_film_fill(constant UcrFilmFillParams& params [[buffer(0)]],
                          device float* color [[buffer(1)]],
                          device float* depth [[buffer(2)]],
                          device int32_t* primId [[buffer(3)]],
                          uint2 gid [[thread_position_in_grid]])
{
    ucr_film_fill_pixel(params, gid.x, gid.y, color, depth, primId);
}

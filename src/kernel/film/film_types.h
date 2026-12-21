// The film the kernels add samples to (film.h), where each backend has it. Apart from the kernels,
// so that a backend's host code can fill one in without compiling them.
#pragma once

#include "kernel/compat/compat.h"

struct UcrFilm
{
    ucr_global ucr_float4* accum;      // sums, coverage in w
    ucr_global ucr_float4* accumHalf;  // of every second sample, doubled
    ucr_global ucr_float4* color;
    ucr_global float* depth;
    ucr_global int32_t* primId;
    ucr_global int32_t* instanceId;
    ucr_global int32_t* elementId;
    ucr_global uint32_t* pixelCount;
    ucr_global ucr_float4* cascades;   // UCR_FIREFLY_CASCADES per pixel (rgb sum, splat weight in w), or null
};

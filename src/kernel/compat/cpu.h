// Compatibility layer for kernels compiled as C++ on the host.
#pragma once

#include <cmath>
#include <cstdint>

#define UCR_TARGET_CPU 1

#define ucr_device_fn inline
#define ucr_global
#define ucr_constant const

struct ucr_float4
{
    float x, y, z, w;
};

ucr_device_fn ucr_float4 ucr_make_float4(float x, float y, float z, float w)
{
    return ucr_float4{x, y, z, w};
}

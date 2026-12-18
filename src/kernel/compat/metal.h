// Compatibility layer for Metal Shading Language.
#pragma once

#include <metal_stdlib>

using namespace metal;

#define UCR_TARGET_METAL 1

#define ucr_device_fn inline
#define ucr_global device
#define ucr_constant constant

typedef float4 ucr_float4;

ucr_device_fn ucr_float4 ucr_make_float4(float x, float y, float z, float w)
{
    return float4(x, y, z, w);
}

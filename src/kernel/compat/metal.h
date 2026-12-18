// Compatibility layer for Metal Shading Language.
#pragma once

#include <metal_stdlib>

using namespace metal;

#define UCR_TARGET_METAL 1

#define ucr_device_fn inline
#define ucr_global device
#define ucr_constant constant
#define ucr_private thread
// Member functions called on objects in thread memory.
#define ucr_method thread

// A pointer stored in a buffer: 8 bytes on every target.
#define UCR_PTR(T) device const T*

typedef float4 ucr_float4;
typedef float3 ucr_float3;

ucr_device_fn ucr_float3 ucr_make_float3(float x, float y, float z)
{
    return float3(x, y, z);
}

ucr_device_fn ucr_float4 ucr_make_float4(float x, float y, float z, float w)
{
    return float4(x, y, z, w);
}

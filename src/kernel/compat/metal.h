// Compatibility layer for Metal Shading Language.
#pragma once

#include <metal_stdlib>

using namespace metal;

#define UCR_TARGET_METAL 1

#define ucr_device_fn inline
#define ucr_device_inline_fn inline
#define ucr_device_call_fn inline  // a function of its own where that pays (compat/cuda.h)
// As kernel/compat/cuda.h has them.
#define ucr_fast_sqrt(x) sqrt(x)
#define ucr_fast_rsqrt(x) (1.0f / sqrt(x))
// Sine and cosine of an angle of any size, which a material's program may ask for (compat/cuda.h).
#define ucr_wide_sin(x) sin(x)
#define ucr_wide_cos(x) cos(x)
// A struct a function only reads (compat/cpu.h).
#define ucr_in(T) T
#define ucr_global device
#define ucr_constant constant
#define ucr_private thread
// Member functions called on objects in thread memory.
#define ucr_method thread

// A pointer stored in a buffer: 8 bytes on every target.
#define UCR_PTR(T) device const T*
#define UCR_MUTABLE_PTR(T) device T*

typedef float4 ucr_float4;
typedef float3 ucr_float3;
typedef float2 ucr_float2;

ucr_device_fn ucr_float2 ucr_make_float2(float x, float y)
{
    return float2(x, y);
}

ucr_device_fn ucr_float3 ucr_make_float3(float x, float y, float z)
{
    return float3(x, y, z);
}

ucr_device_fn ucr_float4 ucr_make_float4(float x, float y, float z, float w)
{
    return float4(x, y, z, w);
}

// Four floats from an address that is a multiple of 16 bytes.
ucr_device_fn ucr_float4 ucr_load_float4(device const float* at)
{
    return ucr_make_float4(at[0], at[1], at[2], at[3]);
}

ucr_device_fn bool ucr_is_finite(ucr_float3 v)
{
    return all(isfinite(v));
}

// A 16-bit float as it is in a buffer.
ucr_device_fn float ucr_half(uint16_t h)
{
    return float(as_type<half>(h));
}

// Relaxed atomics on buffer memory.
ucr_device_fn void ucr_atomic_add(device float* p, float v)
{
    atomic_fetch_add_explicit(reinterpret_cast<device atomic_float*>(p), v, memory_order_relaxed);
}
ucr_device_fn uint32_t ucr_atomic_load(device uint32_t* p)
{
    return atomic_load_explicit(reinterpret_cast<device atomic_uint*>(p), memory_order_relaxed);
}
// Stores desired where the value is expected; returns the value found.
ucr_device_fn uint32_t ucr_atomic_cas(device uint32_t* p, uint32_t expected, uint32_t desired)
{
    atomic_compare_exchange_weak_explicit(reinterpret_cast<device atomic_uint*>(p), &expected, desired,
                                          memory_order_relaxed, memory_order_relaxed);
    return expected;
}

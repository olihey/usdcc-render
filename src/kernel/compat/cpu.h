// Compatibility layer for kernels compiled as C++ on the host.
#pragma once

#include "kernel/compat/vec.h"

#include <string.h>

#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#endif

#define UCR_TARGET_CPU 1

#define ucr_device_fn inline
// Inline where a compiler would rather call: a step of a loop that was split from it.
#if defined(_MSC_VER) && !defined(__clang__)
#define ucr_device_inline_fn __forceinline
#else
#define ucr_device_inline_fn inline __attribute__((always_inline))
#endif
#define ucr_device_call_fn inline  // a function of its own where that pays (compat/cuda.h)
// As kernel/compat/cuda.h has them.
#define ucr_fast_sqrt(x) sqrt(x)
#define ucr_fast_rsqrt(x) (1.0f / sqrt(x))
// Sine and cosine of an angle of any size, which a material's program may ask for (compat/cuda.h).
#define ucr_wide_sin(x) sin(x)
#define ucr_wide_cos(x) cos(x)
#define ucr_global
#define ucr_constant const
#define ucr_private
// Member functions called on objects in thread memory.
#define ucr_method

// A pointer stored in a buffer: 8 bytes on every target.
#define UCR_PTR(T) const T*
#define UCR_MUTABLE_PTR(T) T*

typedef vec4 ucr_float4;
typedef vec3 ucr_float3;
typedef vec2 ucr_float2;

ucr_device_fn ucr_float2 ucr_make_float2(float x, float y)
{
    return ucr_float2{x, y};
}

ucr_device_fn ucr_float4 ucr_make_float4(float x, float y, float z, float w)
{
    return ucr_float4{x, y, z, w};
}

// Four floats from an address that is a multiple of 16 bytes.
ucr_device_fn ucr_float4 ucr_load_float4(const float* at)
{
    return ucr_make_float4(at[0], at[1], at[2], at[3]);
}

// A 16-bit float as it is in a buffer.
ucr_device_fn float ucr_half(uint16_t h)
{
    const uint32_t exponent = (h >> 10) & 0x1fu, mantissa = h & 0x3ffu;
    const float sign = (h & 0x8000u) != 0u ? -1.0f : 1.0f;
    if (exponent == 0u)
        return sign * std::ldexp(float(mantissa), -24);
    if (exponent == 31u)
        return mantissa != 0u ? NAN : sign * INFINITY;
    return sign * std::ldexp(float(mantissa + 1024u), int(exponent) - 25);
}

// Relaxed atomics on buffer memory.
#if defined(_MSC_VER) && !defined(__clang__)
ucr_device_fn void ucr_atomic_add(float* p, float v)
{
    long* bits = reinterpret_cast<long*>(p);
    long old = *bits;
    for (;;)
    {
        float sum;
        memcpy(&sum, &old, sizeof(sum));
        sum += v;
        long desired;
        memcpy(&desired, &sum, sizeof(desired));
        const long found = _InterlockedCompareExchange(bits, desired, old);
        if (found == old)
            return;
        old = found;
    }
}
ucr_device_fn uint32_t ucr_atomic_load(uint32_t* p)
{
    return *static_cast<volatile uint32_t*>(p);
}
// Stores desired where the value is expected; returns the value found.
ucr_device_fn uint32_t ucr_atomic_cas(uint32_t* p, uint32_t expected, uint32_t desired)
{
    return uint32_t(_InterlockedCompareExchange(reinterpret_cast<long*>(p), long(desired), long(expected)));
}
#else
ucr_device_fn void ucr_atomic_add(float* p, float v)
{
    float old;
    __atomic_load(p, &old, __ATOMIC_RELAXED);
    float sum = old + v;
    while (!__atomic_compare_exchange(p, &old, &sum, true, __ATOMIC_RELAXED, __ATOMIC_RELAXED))
        sum = old + v;
}
ucr_device_fn uint32_t ucr_atomic_load(uint32_t* p)
{
    return __atomic_load_n(p, __ATOMIC_RELAXED);
}
// Stores desired where the value is expected; returns the value found.
ucr_device_fn uint32_t ucr_atomic_cas(uint32_t* p, uint32_t expected, uint32_t desired)
{
    __atomic_compare_exchange_n(p, &expected, desired, false, __ATOMIC_RELAXED, __ATOMIC_RELAXED);
    return expected;
}
#endif

ucr_device_fn ucr_float3 ucr_make_float3(float x, float y, float z)
{
    return ucr_float3(x, y, z);
}

ucr_device_fn bool ucr_is_finite(ucr_float3 v)
{
    return isfinite(v.x) && isfinite(v.y) && isfinite(v.z);
}

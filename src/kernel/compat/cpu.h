// Compatibility layer for kernels compiled as C++ on the host.
#pragma once

#include <cmath>
// libc++ declares the float overloads of sqrt, fabs, cos, sin and pow at global scope too.
#include <math.h>
#include <cstdint>

#define UCR_TARGET_CPU 1

#define ucr_device_fn inline
#define ucr_global
#define ucr_constant const
#define ucr_private
// Member functions called on objects in thread memory.
#define ucr_method

// A pointer stored in a buffer: 8 bytes on every target.
#define UCR_PTR(T) const T*
#define UCR_MUTABLE_PTR(T) T*

struct ucr_float4
{
    float x, y, z, w;
};

ucr_device_fn ucr_float4 ucr_make_float4(float x, float y, float z, float w)
{
    return ucr_float4{x, y, z, w};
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

// What MSL has built in for float3 and scalars, under the same names.
struct ucr_float3
{
    float x, y, z;
};

ucr_device_fn ucr_float3 ucr_make_float3(float x, float y, float z)
{
    return ucr_float3{x, y, z};
}

ucr_device_fn ucr_float3 operator+(ucr_float3 a, ucr_float3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
ucr_device_fn ucr_float3 operator-(ucr_float3 a, ucr_float3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
ucr_device_fn ucr_float3 operator*(ucr_float3 a, ucr_float3 b) { return {a.x * b.x, a.y * b.y, a.z * b.z}; }
ucr_device_fn ucr_float3 operator/(ucr_float3 a, ucr_float3 b) { return {a.x / b.x, a.y / b.y, a.z / b.z}; }
ucr_device_fn ucr_float3 operator*(ucr_float3 a, float s) { return {a.x * s, a.y * s, a.z * s}; }
ucr_device_fn ucr_float3 operator*(float s, ucr_float3 a) { return {a.x * s, a.y * s, a.z * s}; }
ucr_device_fn ucr_float3 operator/(ucr_float3 a, float s) { return {a.x / s, a.y / s, a.z / s}; }
ucr_device_fn ucr_float3 operator-(ucr_float3 a) { return {-a.x, -a.y, -a.z}; }
ucr_device_fn ucr_float3& operator+=(ucr_float3& a, ucr_float3 b) { a = a + b; return a; }
ucr_device_fn ucr_float3& operator*=(ucr_float3& a, ucr_float3 b) { a = a * b; return a; }
ucr_device_fn ucr_float3& operator*=(ucr_float3& a, float s) { a = a * s; return a; }

ucr_device_fn float dot(ucr_float3 a, ucr_float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
ucr_device_fn ucr_float3 cross(ucr_float3 a, ucr_float3 b)
{
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
ucr_device_fn float length(ucr_float3 a) { return std::sqrt(dot(a, a)); }
ucr_device_fn ucr_float3 normalize(ucr_float3 a) { return a / length(a); }
ucr_device_fn float clamp(float v, float lo, float hi) { return v < lo ? lo : (v > hi ? hi : v); }
ucr_device_fn float max(float a, float b) { return a > b ? a : b; }
ucr_device_fn float min(float a, float b) { return a < b ? a : b; }
ucr_device_fn ucr_float3 max(ucr_float3 a, ucr_float3 b) { return {max(a.x, b.x), max(a.y, b.y), max(a.z, b.z)}; }
ucr_device_fn float mix(float a, float b, float t) { return a + (b - a) * t; }
ucr_device_fn ucr_float3 mix(ucr_float3 a, ucr_float3 b, float t) { return a + (b - a) * t; }

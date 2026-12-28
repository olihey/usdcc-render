// Compatibility layer for kernels compiled as CUDA for OptiX.
//
// The compiler is NVRTC with --device-as-default-execution-space: every function is device
// code without __device__ on it, which is what lets the vendored sources (OpenPBR, OpenQMC)
// compile unchanged. nvcc has no such switch. NVRTC has no system headers either; the few
// the kernels name are in kernel/compat/cuda_std.
#pragma once

#include "kernel/compat/vec.h"

#define UCR_TARGET_CUDA 1

// UCR_CUDA_FORCE_INLINE: every function of the kernels goes into its caller, whatever NVRTC makes of
// its size. A call that stays costs more on a GPU than on a processor. For kernels compiled for
// one scene's features (device/optix/kernel_compiler.h), which are small enough: those for every
// scene take six times as long to compile with it, and gain a tenth.
#ifdef UCR_CUDA_FORCE_INLINE
#define ucr_device_fn __forceinline__
#else
#define ucr_device_fn inline
#endif
#define ucr_device_inline_fn ucr_device_fn
// UCR_CUDA_CALLS: the few functions marked ucr_device_call_fn stay functions that are called. OptiX
// keeps a thread's stack across each trace, and moves it when threads are reordered; what a
// called function has on it is not part of that (the material interpreter's registers, 1.5 KB).
// An argument larger than a vector is on the caller's stack, though: UCR_DEVICE_CALLS says to
// pass such a function what it can make its own of (kernel/integrator/path_trace.h).
// For the kernels compiled for one scene: of OptiX-IR no pipeline links with such a function
// (cmake/UcrCuda.cmake).
#ifdef UCR_CUDA_CALLS
#define ucr_device_call_fn __attribute__((noinline))
#define UCR_DEVICE_CALLS 1
#else
#define ucr_device_call_fn ucr_device_fn
#endif
// Square roots good to a last bit or so, where what they decide needs no more (picking a light): exactly
// rounded ones take longer.
#define ucr_fast_sqrt(x) __nvvm_sqrt_approx_f(x)
#define ucr_fast_rsqrt(x) __nvvm_rsqrt_approx_f(x)
// CUDA's sin and cos bring the code that reduces huge angles with every use, and seven words of a thread's
// memory for it. These are the same steps with the same numbers without that code, so to the bit the same
// up to 105615, and of no use beyond; the angles here are a few turns. The names are taken over as macros,
// for the vendored sources use them too; of a call only, so std::sin stays.
__forceinline__ float ucr_sine_of_quarter(float x, int more)
{
    const int turns = __float2int_rn(x * __int_as_float(0x3f22f983));  // quarter turns, by 2 / pi
    const float t = float(turns);
    float r = fmaf(t, __int_as_float(0xbfc90fda), x);  // less pi / 2 each, in three parts
    r = fmaf(t, __int_as_float(0xb3a22168), r);
    r = fmaf(t, __int_as_float(0xa7c234c5), r);
    const int quarter = turns + more;
    const bool cosine = (quarter & 1) != 0;
    const float s = r * r, first = cosine ? 1.0f : r;
    float p = cosine ? fmaf(__int_as_float(0x37cbac00), s, __int_as_float(0xbab607ed)) : __int_as_float(0xb94d4153);
    p = fmaf(p, s, cosine ? __int_as_float(0x3d2aaabb) : __int_as_float(0x3c0885e4));
    p = fmaf(p, s, cosine ? __int_as_float(0xbeffffff) : __int_as_float(0xbe2aaaa8));
    p = fmaf(p, fmaf(s, first, 0.0f), first);
    return (quarter & 2) != 0 ? fmaf(p, -1.0f, 0.0f) : p;
}
__forceinline__ float ucr_sin(float x)
{
    return ucr_sine_of_quarter(x, 0);
}
__forceinline__ float ucr_cos(float x)
{
    return ucr_sine_of_quarter(x, 1);
}
__forceinline__ vec3 ucr_sin(vec3 v)
{
    return vec3(ucr_sin(v.x), ucr_sin(v.y), ucr_sin(v.z));
}
__forceinline__ vec3 ucr_cos(vec3 v)
{
    return vec3(ucr_cos(v.x), ucr_cos(v.y), ucr_cos(v.z));
}
#define sin(x) ucr_sin(x)
#define cos(x) ucr_cos(x)
// Of an angle of any size, which a material's program may ask for.
#define ucr_wide_sin(x) sinf(x)
#define ucr_wide_cos(x) cosf(x)
// A struct a function only reads (compat/cpu.h).
#define ucr_in(T) T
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

// Four floats from an address that is a multiple of 16 bytes, in one read.
ucr_device_fn ucr_float4 ucr_load_float4(const float* at)
{
    const float4 v = *reinterpret_cast<const float4*>(at);
    return ucr_float4{v.x, v.y, v.z, v.w};
}

// A 16-bit float as it is in a buffer.
ucr_device_fn float ucr_half(uint16_t h)
{
    const uint32_t exponent = (h >> 10) & 0x1fu, mantissa = h & 0x3ffu;
    const float sign = (h & 0x8000u) != 0u ? -1.0f : 1.0f;
    if (exponent == 0u)
        return sign * ldexpf(float(mantissa), -24);
    if (exponent == 31u)
        return mantissa != 0u ? NAN : sign * INFINITY;
    return sign * ldexpf(float(mantissa + 1024u), int(exponent) - 25);
}

// Relaxed atomics on buffer memory.
ucr_device_fn void ucr_atomic_add(float* p, float v)
{
    atomicAdd(p, v);
}
ucr_device_fn uint32_t ucr_atomic_load(uint32_t* p)
{
    return *static_cast<volatile uint32_t*>(p);
}
// Stores desired where the value is expected; returns the value found.
ucr_device_fn uint32_t ucr_atomic_cas(uint32_t* p, uint32_t expected, uint32_t desired)
{
    return atomicCAS(p, expected, desired);
}

ucr_device_fn ucr_float3 ucr_make_float3(float x, float y, float z)
{
    return ucr_float3(x, y, z);
}

ucr_device_fn bool ucr_is_finite(ucr_float3 v)
{
    return isfinite(v.x) && isfinite(v.y) && isfinite(v.z);
}

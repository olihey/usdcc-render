// Stand-in for the CUDA toolkit's <vector_functions.h> when the kernels are compiled by NVRTC:
// what makes the vector types of vector_types.h.
#pragma once

#include "vector_types.h"

static __forceinline__ __device__ float2 make_float2(float x, float y)
{
    float2 v;
    v.x = x;
    v.y = y;
    return v;
}
static __forceinline__ __device__ float3 make_float3(float x, float y, float z)
{
    float3 v;
    v.x = x;
    v.y = y;
    v.z = z;
    return v;
}
static __forceinline__ __device__ float4 make_float4(float x, float y, float z, float w)
{
    float4 v;
    v.x = x;
    v.y = y;
    v.z = z;
    v.w = w;
    return v;
}

static __forceinline__ __device__ int2 make_int2(int x, int y)
{
    int2 v;
    v.x = x;
    v.y = y;
    return v;
}
static __forceinline__ __device__ int3 make_int3(int x, int y, int z)
{
    int3 v;
    v.x = x;
    v.y = y;
    v.z = z;
    return v;
}
static __forceinline__ __device__ int4 make_int4(int x, int y, int z, int w)
{
    int4 v;
    v.x = x;
    v.y = y;
    v.z = z;
    v.w = w;
    return v;
}

static __forceinline__ __device__ uint2 make_uint2(unsigned int x, unsigned int y)
{
    uint2 v;
    v.x = x;
    v.y = y;
    return v;
}
static __forceinline__ __device__ uint3 make_uint3(unsigned int x, unsigned int y, unsigned int z)
{
    uint3 v;
    v.x = x;
    v.y = y;
    v.z = z;
    return v;
}
static __forceinline__ __device__ uint4 make_uint4(unsigned int x, unsigned int y, unsigned int z, unsigned int w)
{
    uint4 v;
    v.x = x;
    v.y = y;
    v.z = z;
    v.w = w;
    return v;
}

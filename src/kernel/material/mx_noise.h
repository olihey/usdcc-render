// MaterialX's noise functions: Perlin, fractal, cell and Worley noise, as MaterialX's
// mx_noise.glsl has them (itself from Open Shading Language's oslnoise.h), so values match
// MaterialX's code generators and OSL exactly. Scalar code over float arrays, for MSL and C++.
//
// Original copyright notice of OSL's noise:
// Copyright (c) 2009-2010 Sony Pictures Imageworks Inc., et al. All Rights Reserved.
// Redistribution and use in source and binary forms, with or without modification, are
// permitted provided that the following conditions are met:
// * Redistributions of source code must retain the above copyright notice, this list of
//   conditions and the following disclaimer.
// * Redistributions in binary form must reproduce the above copyright notice, this list of
//   conditions and the following disclaimer in the documentation and/or other materials
//   provided with the distribution.
// * Neither the name of Sony Pictures Imageworks nor the names of its contributors may be used
//   to endorse or promote products derived from this software without specific prior written
//   permission.
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR
// IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY
// AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR
// CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
// CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
// SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
// THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR
// OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
// POSSIBILITY OF SUCH DAMAGE.
#pragma once

#include "kernel/compat/compat.h"

// The functions here that are long enough to be called, where a kernel has many uses of them
// (device/optix/material_programs.h).
#ifndef ucr_device_noise_fn
#define ucr_device_noise_fn ucr_device_fn
#endif

ucr_device_fn int32_t ucr_mx_floor(float x)
{
    return int32_t(floor(x));
}

ucr_device_fn float ucr_mx_floorfrac(float x, ucr_private int32_t& i)
{
    i = ucr_mx_floor(x);
    return x - float(i);
}

ucr_device_fn uint32_t ucr_mx_rotl32(uint32_t x, uint32_t k)
{
    return (x << k) | (x >> (32u - k));
}

ucr_device_fn void ucr_mx_bjmix(ucr_private uint32_t& a, ucr_private uint32_t& b, ucr_private uint32_t& c)
{
    a -= c; a ^= ucr_mx_rotl32(c, 4); c += b;
    b -= a; b ^= ucr_mx_rotl32(a, 6); a += c;
    c -= b; c ^= ucr_mx_rotl32(b, 8); b += a;
    a -= c; a ^= ucr_mx_rotl32(c, 16); c += b;
    b -= a; b ^= ucr_mx_rotl32(a, 19); a += c;
    c -= b; c ^= ucr_mx_rotl32(b, 4); b += a;
}

ucr_device_fn uint32_t ucr_mx_bjfinal(uint32_t a, uint32_t b, uint32_t c)
{
    c ^= b; c -= ucr_mx_rotl32(b, 14);
    a ^= c; a -= ucr_mx_rotl32(c, 11);
    b ^= a; b -= ucr_mx_rotl32(a, 25);
    c ^= b; c -= ucr_mx_rotl32(b, 16);
    a ^= c; a -= ucr_mx_rotl32(c, 4);
    b ^= a; b -= ucr_mx_rotl32(a, 14);
    c ^= b; c -= ucr_mx_rotl32(b, 24);
    return c;
}

ucr_device_fn float ucr_mx_bits_to_01(uint32_t bits)
{
    return float(bits) / float(0xffffffffu);
}

ucr_device_fn float ucr_mx_fade(float t)
{
    return t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f);
}

ucr_device_fn uint32_t ucr_mx_seed(uint32_t len)
{
    return 0xdeadbeefu + (len << 2u) + 13u;
}

ucr_device_fn uint32_t ucr_mx_hash(int32_t x, int32_t y)
{
    const uint32_t s = ucr_mx_seed(2u);
    return ucr_mx_bjfinal(s + uint32_t(x), s + uint32_t(y), s);
}

ucr_device_fn uint32_t ucr_mx_hash(int32_t x, int32_t y, int32_t z)
{
    const uint32_t s = ucr_mx_seed(3u);
    return ucr_mx_bjfinal(s + uint32_t(x), s + uint32_t(y), s + uint32_t(z));
}

ucr_device_fn float ucr_mx_negate_if(float v, bool b)
{
    return b ? -v : v;
}

ucr_device_fn float ucr_mx_gradient(uint32_t hash, float x, float y)
{
    const uint32_t h = hash & 7u;
    const float u = h < 4u ? x : y;
    const float v = 2.0f * (h < 4u ? y : x);
    return ucr_mx_negate_if(u, (h & 1u) != 0u) + ucr_mx_negate_if(v, (h & 2u) != 0u);
}

ucr_device_fn float ucr_mx_gradient(uint32_t hash, float x, float y, float z)
{
    const uint32_t h = hash & 15u;
    const float u = h < 8u ? x : y;
    const float v = h < 4u ? y : ((h == 12u || h == 14u) ? x : z);
    return ucr_mx_negate_if(u, (h & 1u) != 0u) + ucr_mx_negate_if(v, (h & 2u) != 0u);
}

ucr_device_fn float ucr_mx_bilerp(float v0, float v1, float v2, float v3, float s, float t)
{
    const float s1 = 1.0f - s;
    return (1.0f - t) * (v0 * s1 + v1 * s) + t * (v2 * s1 + v3 * s);
}

ucr_device_fn float ucr_mx_trilerp(float v0, float v1, float v2, float v3, float v4, float v5, float v6,
                                   float v7, float s, float t, float r)
{
    const float s1 = 1.0f - s;
    const float t1 = 1.0f - t;
    const float r1 = 1.0f - r;
    return r1 * (t1 * (v0 * s1 + v1 * s) + t * (v2 * s1 + v3 * s)) +
           r * (t1 * (v4 * s1 + v5 * s) + t * (v6 * s1 + v7 * s));
}

// Perlin noise of 2 or 3 dimensions (dims), one channel per entry of out: channel -1 is the
// float noise, channels 0-2 the vector noise, whose hash is split into bytes.
ucr_device_fn float ucr_mx_perlin(int dims, ucr_private const float* p, int channel)
{
    int32_t X, Y, Z = 0;
    const float fx = ucr_mx_floorfrac(p[0], X);
    const float fy = ucr_mx_floorfrac(p[1], Y);
    const float fz = dims == 3 ? ucr_mx_floorfrac(p[2], Z) : 0.0f;
    const uint32_t shift = channel < 0 ? 0u : uint32_t(channel) * 8u;
    const uint32_t mask = channel < 0 ? 0xffffffffu : 0xffu;
    if (dims == 2)
    {
        const float r = ucr_mx_bilerp(
            ucr_mx_gradient((ucr_mx_hash(X, Y) >> shift) & mask, fx, fy),
            ucr_mx_gradient((ucr_mx_hash(X + 1, Y) >> shift) & mask, fx - 1.0f, fy),
            ucr_mx_gradient((ucr_mx_hash(X, Y + 1) >> shift) & mask, fx, fy - 1.0f),
            ucr_mx_gradient((ucr_mx_hash(X + 1, Y + 1) >> shift) & mask, fx - 1.0f, fy - 1.0f),
            ucr_mx_fade(fx), ucr_mx_fade(fy));
        return 0.6616f * r;
    }
    const float r = ucr_mx_trilerp(
        ucr_mx_gradient((ucr_mx_hash(X, Y, Z) >> shift) & mask, fx, fy, fz),
        ucr_mx_gradient((ucr_mx_hash(X + 1, Y, Z) >> shift) & mask, fx - 1.0f, fy, fz),
        ucr_mx_gradient((ucr_mx_hash(X, Y + 1, Z) >> shift) & mask, fx, fy - 1.0f, fz),
        ucr_mx_gradient((ucr_mx_hash(X + 1, Y + 1, Z) >> shift) & mask, fx - 1.0f, fy - 1.0f, fz),
        ucr_mx_gradient((ucr_mx_hash(X, Y, Z + 1) >> shift) & mask, fx, fy, fz - 1.0f),
        ucr_mx_gradient((ucr_mx_hash(X + 1, Y, Z + 1) >> shift) & mask, fx - 1.0f, fy, fz - 1.0f),
        ucr_mx_gradient((ucr_mx_hash(X, Y + 1, Z + 1) >> shift) & mask, fx, fy - 1.0f, fz - 1.0f),
        ucr_mx_gradient((ucr_mx_hash(X + 1, Y + 1, Z + 1) >> shift) & mask, fx - 1.0f, fy - 1.0f, fz - 1.0f),
        ucr_mx_fade(fx), ucr_mx_fade(fy), ucr_mx_fade(fz));
    return 0.9820f * r;
}

// The noise2d / noise3d nodes before amplitude and pivot: width 1 the float noise; 2 and 3 the
// vector noise; 4 the vector noise and a float noise at an offset.
ucr_device_noise_fn void ucr_mx_noise(int dims, int width, ucr_private const float* p, ucr_private float* out)
{
    if (width == 1)
    {
        out[0] = ucr_mx_perlin(dims, p, -1);
        return;
    }
    for (int k = 0; k < 3 && k < width; ++k)
        out[k] = ucr_mx_perlin(dims, p, k);
    if (width == 4)
    {
        float q[3] = {p[0] + 19.0f, p[1] + 73.0f, dims == 3 ? p[2] + 29.0f : 0.0f};
        out[3] = ucr_mx_perlin(dims, q, -1);
    }
}

// The fractal2d / fractal3d nodes before amplitude: a sum of octaves. Width 2 is two float
// fractals, the second at an offset; width 4 the vector fractal and an offset float one.
ucr_device_fn float ucr_mx_fractal_channel(int dims, ucr_private const float* p0, int channel, int octaves,
                                           float lacunarity, float diminish)
{
    float p[3] = {p0[0], p0[1], dims == 3 ? p0[2] : 0.0f};
    float result = 0.0f;
    float amplitude = 1.0f;
    for (int i = 0; i < octaves; ++i)
    {
        result += amplitude * ucr_mx_perlin(dims, p, channel);
        amplitude *= diminish;
        p[0] *= lacunarity;
        p[1] *= lacunarity;
        p[2] *= lacunarity;
    }
    return result;
}

ucr_device_noise_fn void ucr_mx_fractal(int dims, int width, ucr_private const float* p, int octaves, float lacunarity,
                                  float diminish, ucr_private float* out)
{
    // Octaves are a uniform integer; a runaway value would stall the GPU.
    octaves = octaves < 0 ? 0 : (octaves > 16 ? 16 : octaves);
    float q[3] = {p[0] + 19.0f, p[1] + 193.0f, dims == 3 ? p[2] + 17.0f : 0.0f};
    if (width == 1)
        out[0] = ucr_mx_fractal_channel(dims, p, -1, octaves, lacunarity, diminish);
    else if (width == 2)
    {
        out[0] = ucr_mx_fractal_channel(dims, p, -1, octaves, lacunarity, diminish);
        out[1] = ucr_mx_fractal_channel(dims, q, -1, octaves, lacunarity, diminish);
    }
    else
    {
        for (int k = 0; k < 3; ++k)
            out[k] = ucr_mx_fractal_channel(dims, p, k, octaves, lacunarity, diminish);
        if (width == 4)
            out[3] = ucr_mx_fractal_channel(dims, q, -1, octaves, lacunarity, diminish);
    }
}

// Cell noise: a value in [0, 1] per integer cell.
ucr_device_fn float ucr_mx_cell_noise(int dims, ucr_private const float* p)
{
    if (dims == 2)
        return ucr_mx_bits_to_01(ucr_mx_hash(ucr_mx_floor(p[0]), ucr_mx_floor(p[1])));
    return ucr_mx_bits_to_01(ucr_mx_hash(ucr_mx_floor(p[0]), ucr_mx_floor(p[1]), ucr_mx_floor(p[2])));
}

ucr_device_fn void ucr_mx_cell_noise_vec3(int dims, ucr_private const float* p, ucr_private float* out)
{
    const int32_t ix = ucr_mx_floor(p[0]);
    const int32_t iy = ucr_mx_floor(p[1]);
    if (dims == 2)
    {
        for (int k = 0; k < 3; ++k)
            out[k] = ucr_mx_bits_to_01(ucr_mx_hash(ix, iy, k));
        return;
    }
    const int32_t iz = ucr_mx_floor(p[2]);
    uint32_t a = ucr_mx_seed(4u), b = a, c = a;
    a += uint32_t(ix);
    b += uint32_t(iy);
    c += uint32_t(iz);
    ucr_mx_bjmix(a, b, c);
    for (int k = 0; k < 3; ++k)
        out[k] = ucr_mx_bits_to_01(ucr_mx_bjfinal(a + uint32_t(k), b, c));
}

// Worley noise: distances to the nearest 1-3 jittered feature points (style 0) or the cell
// noise of the nearest one (style 1), Euclidean metric as the nodes use.
ucr_device_noise_fn void ucr_mx_worley(int dims, int width, ucr_private const float* p, float jitter, int style,
                                 ucr_private float* out)
{
    int32_t X, Y, Z = 0;
    float local[3];
    local[0] = ucr_mx_floorfrac(p[0], X);
    local[1] = ucr_mx_floorfrac(p[1], Y);
    local[2] = dims == 3 ? ucr_mx_floorfrac(p[2], Z) : 0.0f;
    float sqdist[3] = {1e6f, 1e6f, 1e6f};
    float minpos[3] = {0.0f, 0.0f, 0.0f};
    const int zRange = dims == 3 ? 1 : 0;
    for (int x = -1; x <= 1; ++x)
        for (int y = -1; y <= 1; ++y)
            for (int z = -zRange; z <= zRange; ++z)
            {
                float cell[3] = {float(x + X), float(y + Y), float(z + Z)};
                float off[3];
                ucr_mx_cell_noise_vec3(dims, cell, off);
                float d[3];
                d[0] = float(x) + (off[0] - 0.5f) * jitter + 0.5f - local[0];
                d[1] = float(y) + (off[1] - 0.5f) * jitter + 0.5f - local[1];
                d[2] = dims == 3 ? float(z) + (off[2] - 0.5f) * jitter + 0.5f - local[2] : 0.0f;
                const float dist = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                if (dist < sqdist[0])
                {
                    sqdist[2] = sqdist[1];
                    sqdist[1] = sqdist[0];
                    sqdist[0] = dist;
                    minpos[0] = d[0];
                    minpos[1] = d[1];
                    minpos[2] = d[2];
                }
                else if (dist < sqdist[1])
                {
                    sqdist[2] = sqdist[1];
                    sqdist[1] = dist;
                }
                else if (dist < sqdist[2])
                    sqdist[2] = dist;
            }
    if (style == 1)
    {
        float q[3] = {minpos[0] + p[0], minpos[1] + p[1], dims == 3 ? minpos[2] + p[2] : 0.0f};
        if (width == 1)
            out[0] = ucr_mx_cell_noise(dims, q);
        else
            ucr_mx_cell_noise_vec3(dims, q, out);
        return;
    }
    for (int k = 0; k < width && k < 3; ++k)
        out[k] = sqrt(sqdist[k]);
}

ucr_device_fn uint32_t ucr_mx_hash(int32_t x, int32_t y, int32_t z, int32_t w)
{
    uint32_t a = ucr_mx_seed(4u), b = a, c = a;
    a += uint32_t(x);
    b += uint32_t(y);
    c += uint32_t(z);
    ucr_mx_bjmix(a, b, c);
    a += uint32_t(w);
    return ucr_mx_bjfinal(a, b, c);
}

ucr_device_fn float ucr_mx_cell_noise4(float x, float y, float z, float w)
{
    return ucr_mx_bits_to_01(ucr_mx_hash(ucr_mx_floor(x), ucr_mx_floor(y), ucr_mx_floor(z), ucr_mx_floor(w)));
}

ucr_device_fn void ucr_mx_cell_noise_vec3_4d(float x, float y, float z, float w, ucr_private float* out)
{
    uint32_t a = ucr_mx_seed(5u), b = a, c = a;
    a += uint32_t(ucr_mx_floor(x));
    b += uint32_t(ucr_mx_floor(y));
    c += uint32_t(ucr_mx_floor(z));
    ucr_mx_bjmix(a, b, c);
    a += uint32_t(ucr_mx_floor(w));
    out[0] = ucr_mx_bits_to_01(ucr_mx_bjfinal(a, b, c));
    out[1] = ucr_mx_bits_to_01(ucr_mx_bjfinal(a, b + 1u, c));
    out[2] = ucr_mx_bits_to_01(ucr_mx_bjfinal(a, b + 2u, c));
}

// MaterialX mx_flake.glsl: Arvo random rotation + 3x3x3 cell flake overlap test.
ucr_device_fn void ucr_mx_rotate_flake(ucr_private const float* p, ucr_private const float* i, ucr_private float* out)
{
    const float twoPi = 6.28318530717958647692f;
    const float theta = twoPi * i[0];
    const float phi = twoPi * i[1];
    const float z = i[2] * 2.0f;
    const float r = sqrt(z);
    const float vx = sin(phi) * r;
    const float vy = cos(phi) * r;
    const float vz = sqrt(2.0f - z);
    const float s_theta = sin(theta);
    const float c_theta = cos(theta);
    const float sx = vx * c_theta - vy * s_theta;
    const float sy = vx * s_theta + vy * c_theta;
    // Column-major mat3 * p matching GLSL/MSL mx_rotate_flake.
    out[0] = (vx * sx - c_theta) * p[0] + (vy * sx + s_theta) * p[1] + (vz * sx) * p[2];
    out[1] = (vx * sy - s_theta) * p[0] + (vy * sy - c_theta) * p[1] + (vz * sy) * p[2];
    out[2] = (vx * vz) * p[0] + (vy * vz) * p[1] + (1.0f - z) * p[2];
}

ucr_device_fn float ucr_mx_flake_density_to_probability(float x)
{
    const float xx = x * x;
    return (-26.19771808f * xx + 26.39663835f * x) /
           (85.53857017f * xx * x - 102.35069432f * xx - 101.42634862f * x + 118.45082288f);
}

// mode 0: (float(id), rand, presence, 0.0f)
// mode 1: local tangent-space normal (cos(phi)*sin_theta, sin(phi)*sin_theta, cos_theta, presence)
ucr_device_noise_fn void ucr_mx_flake(ucr_private const float* position, float size, float roughness, float coverage,
                                int mode, ucr_private float* out)
{
    const float probability = ucr_mx_flake_density_to_probability(clamp(coverage, 0.0f, 1.0f));
    const float flake_diameter = 1.5f / sqrt(3.0f);
    const float diamSq3 = flake_diameter * flake_diameter * 3.0f;
    float P[3] = {position[0] / size, position[1] / size, position[2] / size};
    float base_P[3] = {floor(P[0]), floor(P[1]), floor(P[2])};

    float flake_priority = 0.0f;
    float flake_cell[3] = {0.0f, 0.0f, 0.0f};
    for (int i = -1; i < 2; ++i)
        for (int j = -1; j < 2; ++j)
            for (int k = -1; k < 2; ++k)
            {
                float cell_pos[3] = {base_P[0] + float(i), base_P[1] + float(j), base_P[2] + float(k)};
                float PP[3] = {P[0] - cell_pos[0] - 0.5f, P[1] - cell_pos[1] - 0.5f, P[2] - cell_pos[2] - 0.5f};
                if (PP[0] * PP[0] + PP[1] * PP[1] + PP[2] * PP[2] >= diamSq3)
                    continue;
                if (ucr_mx_cell_noise(3, cell_pos) > probability)
                    continue;
                const float priority = ucr_mx_cell_noise4(cell_pos[0], cell_pos[1], cell_pos[2], 3.0f);
                if (priority < flake_priority)
                    continue;
                float rot[3];
                ucr_mx_cell_noise_vec3(3, cell_pos, rot);
                float rpp[3];
                ucr_mx_rotate_flake(PP, rot, rpp);
                if (fabs(rpp[0]) <= flake_diameter && fabs(rpp[1]) <= flake_diameter &&
                    fabs(rpp[2]) <= flake_diameter)
                {
                    flake_priority = priority;
                    flake_cell[0] = cell_pos[0];
                    flake_cell[1] = cell_pos[1];
                    flake_cell[2] = cell_pos[2];
                }
            }

    if (flake_priority <= 0.0f)
    {
        out[0] = 0.0f;
        out[1] = 0.0f;
        out[2] = mode == 1 ? 1.0f : 0.0f;
        out[3] = 0.0f;
        return;
    }

    float flake_noise[3];
    ucr_mx_cell_noise_vec3_4d(flake_cell[0], flake_cell[1], flake_cell[2], 2.0f, flake_noise);
    const float xi0 = flake_noise[0];
    const float xi1 = flake_noise[1];
    const float rand = flake_noise[2];
    if (mode == 0)
    {
        out[0] = float(int32_t(rand * 16777215.0f));
        out[1] = rand;
        out[2] = flake_priority;
        out[3] = 0.0f;
        return;
    }
    const float phi = 6.28318530717958647692f * xi0;
    const float tan_theta = roughness * roughness * sqrt(xi1) / sqrt(1.0f - xi1);
    const float sin_theta = tan_theta / sqrt(1.0f + tan_theta * tan_theta);
    const float cos_theta = sqrt(1.0f - sin_theta * sin_theta);
    out[0] = cos(phi) * sin_theta;
    out[1] = sin(phi) * sin_theta;
    out[2] = cos_theta;
    out[3] = flake_priority;
}

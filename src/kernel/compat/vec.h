// GLSL's vector types and functions in C++, as far as our kernels and OpenPBR's sources
// (third_party/openpbr, which would take GLM for them) use them.
#pragma once

#include <cmath>
#include <cstdint>
// libc++ declares the float overloads of sqrt, fabs, cos, sin and pow at global scope too.
#include <math.h>
#include <stdlib.h>

struct bvec2
{
    bool x, y;
};

struct bvec3
{
    bool x, y, z;
};

struct vec2
{
    float x, y;
    vec2() = default;
    constexpr vec2(float a, float b) : x(a), y(b) {}
    constexpr explicit vec2(float s) : x(s), y(s) {}
    float& operator[](int i) { return i == 0 ? x : y; }
    float operator[](int i) const { return i == 0 ? x : y; }
};

struct vec3
{
    union { float x, r; };
    union { float y, g; };
    union { float z, b; };
    vec3() = default;
    constexpr vec3(float a, float b, float c) : x(a), y(b), z(c) {}
    constexpr explicit vec3(float s) : x(s), y(s), z(s) {}
    constexpr explicit vec3(bvec3 b) : x(b.x ? 1.0f : 0.0f), y(b.y ? 1.0f : 0.0f), z(b.z ? 1.0f : 0.0f) {}
    float& operator[](int i) { return i == 0 ? x : i == 1 ? y : z; }
    float operator[](int i) const { return i == 0 ? x : i == 1 ? y : z; }
};

struct vec4
{
    union { float x, r; };
    union { float y, g; };
    union { float z, b; };
    union { float w, a; };
    vec4() = default;
    constexpr vec4(float x_, float y_, float z_, float w_) : x(x_), y(y_), z(z_), w(w_) {}
    constexpr explicit vec4(float s) : x(s), y(s), z(s), w(s) {}
    constexpr vec4(vec3 v, float w_) : x(v.x), y(v.y), z(v.z), w(w_) {}
};

inline vec2 operator+(vec2 a, vec2 b) { return {a.x + b.x, a.y + b.y}; }
inline vec2 operator-(vec2 a, vec2 b) { return {a.x - b.x, a.y - b.y}; }
inline vec2 operator*(vec2 a, vec2 b) { return {a.x * b.x, a.y * b.y}; }
inline vec2 operator*(vec2 a, float s) { return {a.x * s, a.y * s}; }
inline vec2 operator*(float s, vec2 a) { return a * s; }
inline vec2 operator/(vec2 a, float s) { return {a.x / s, a.y / s}; }
inline vec2 operator-(vec2 a) { return {-a.x, -a.y}; }

inline vec3 operator+(vec3 a, vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline vec3 operator-(vec3 a, vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline vec3 operator*(vec3 a, vec3 b) { return {a.x * b.x, a.y * b.y, a.z * b.z}; }
inline vec3 operator/(vec3 a, vec3 b) { return {a.x / b.x, a.y / b.y, a.z / b.z}; }
inline vec3 operator+(vec3 a, float s) { return {a.x + s, a.y + s, a.z + s}; }
inline vec3 operator+(float s, vec3 a) { return a + s; }
inline vec3 operator-(vec3 a, float s) { return {a.x - s, a.y - s, a.z - s}; }
inline vec3 operator-(float s, vec3 a) { return {s - a.x, s - a.y, s - a.z}; }
inline vec3 operator*(vec3 a, float s) { return {a.x * s, a.y * s, a.z * s}; }
inline vec3 operator*(float s, vec3 a) { return a * s; }
inline vec3 operator/(vec3 a, float s) { return {a.x / s, a.y / s, a.z / s}; }
inline vec3 operator/(float s, vec3 a) { return {s / a.x, s / a.y, s / a.z}; }
inline vec3 operator-(vec3 a) { return {-a.x, -a.y, -a.z}; }
inline vec3& operator+=(vec3& a, vec3 b) { return a = a + b; }
inline vec3& operator-=(vec3& a, vec3 b) { return a = a - b; }
inline vec3& operator*=(vec3& a, vec3 b) { return a = a * b; }
inline vec3& operator/=(vec3& a, vec3 b) { return a = a / b; }
inline vec3& operator+=(vec3& a, float s) { return a = a + s; }
inline vec3& operator-=(vec3& a, float s) { return a = a - s; }
inline vec3& operator*=(vec3& a, float s) { return a = a * s; }
inline vec3& operator/=(vec3& a, float s) { return a = a / s; }

inline vec4 operator+(vec4 a, vec4 b) { return {a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w}; }
inline vec4 operator*(vec4 a, float s) { return {a.x * s, a.y * s, a.z * s, a.w * s}; }
inline vec4 operator/(vec4 a, float s) { return {a.x / s, a.y / s, a.z / s, a.w / s}; }

#if defined(__CUDACC__)
// CUDA declares min and max of scalars itself, and as fmin and fmax, which answer differently from
// ours when an argument is NaN. The kernels get ours, under names CUDA has not taken, so they
// compute what the CPU computes. (A CUDA or OptiX header has to come before this one.)
#define min ucr_min
#define max ucr_max
#endif

// Of scalars, by value and without the standard library's templates, which want equal types.
inline constexpr float max(float a, float b) { return a > b ? a : b; }
inline constexpr float min(float a, float b) { return a < b ? a : b; }
inline constexpr int max(int a, int b) { return a > b ? a : b; }
inline constexpr int min(int a, int b) { return a < b ? a : b; }
inline constexpr uint32_t max(uint32_t a, uint32_t b) { return a > b ? a : b; }
inline constexpr uint32_t min(uint32_t a, uint32_t b) { return a < b ? a : b; }
inline constexpr float clamp(float v, float lo, float hi) { return v < lo ? lo : (v > hi ? hi : v); }
inline constexpr int clamp(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }
inline float mix(float a, float b, float t) { return a + (b - a) * t; }
inline float smoothstep(float lo, float hi, float v)
{
    const float t = clamp((v - lo) / (hi - lo), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

inline float dot(vec2 a, vec2 b) { return a.x * b.x + a.y * b.y; }
inline float length(vec2 a) { return sqrt(dot(a, a)); }
inline vec2 normalize(vec2 a) { return a / length(a); }
inline vec2 max(vec2 a, vec2 b) { return {max(a.x, b.x), max(a.y, b.y)}; }
inline vec2 min(vec2 a, vec2 b) { return {min(a.x, b.x), min(a.y, b.y)}; }
inline bvec2 equal(vec2 a, vec2 b) { return {a.x == b.x, a.y == b.y}; }

inline float dot(vec3 a, vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline vec3 cross(vec3 a, vec3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
inline float length(vec3 a) { return sqrt(dot(a, a)); }
inline vec3 normalize(vec3 a) { return a / length(a); }
inline vec3 reflect(vec3 i, vec3 n) { return i - n * (2.0f * dot(n, i)); }

inline vec3 max(vec3 a, vec3 b) { return {max(a.x, b.x), max(a.y, b.y), max(a.z, b.z)}; }
inline vec3 min(vec3 a, vec3 b) { return {min(a.x, b.x), min(a.y, b.y), min(a.z, b.z)}; }
inline vec3 max(vec3 a, float s) { return max(a, vec3(s)); }
inline vec3 min(vec3 a, float s) { return min(a, vec3(s)); }
inline vec3 clamp(vec3 v, vec3 lo, vec3 hi) { return min(max(v, lo), hi); }
inline vec3 clamp(vec3 v, float lo, float hi) { return clamp(v, vec3(lo), vec3(hi)); }
inline vec3 mix(vec3 a, vec3 b, float t) { return a + (b - a) * t; }
inline vec3 mix(vec3 a, vec3 b, vec3 t) { return a + (b - a) * t; }
inline vec3 abs(vec3 v) { return {fabs(v.x), fabs(v.y), fabs(v.z)}; }
inline vec3 floor(vec3 v) { return {floor(v.x), floor(v.y), floor(v.z)}; }
inline vec3 sqrt(vec3 v) { return {sqrt(v.x), sqrt(v.y), sqrt(v.z)}; }
inline vec3 exp(vec3 v) { return {exp(v.x), exp(v.y), exp(v.z)}; }
inline vec3 log(vec3 v) { return {log(v.x), log(v.y), log(v.z)}; }
inline vec3 cos(vec3 v) { return {cos(v.x), cos(v.y), cos(v.z)}; }
inline vec3 sin(vec3 v) { return {sin(v.x), sin(v.y), sin(v.z)}; }
inline vec3 pow(vec3 v, vec3 e) { return {pow(v.x, e.x), pow(v.y, e.y), pow(v.z, e.z)}; }

inline bvec3 equal(vec3 a, vec3 b) { return {a.x == b.x, a.y == b.y, a.z == b.z}; }
inline bvec3 notEqual(vec3 a, vec3 b) { return {a.x != b.x, a.y != b.y, a.z != b.z}; }
inline bvec3 greaterThan(vec3 a, vec3 b) { return {a.x > b.x, a.y > b.y, a.z > b.z}; }
inline bvec3 greaterThanEqual(vec3 a, vec3 b) { return {a.x >= b.x, a.y >= b.y, a.z >= b.z}; }
inline bvec3 lessThan(vec3 a, vec3 b) { return {a.x < b.x, a.y < b.y, a.z < b.z}; }
inline bool all(bvec3 v) { return v.x && v.y && v.z; }
inline bool all(bvec2 v) { return v.x && v.y; }
inline bool any(bvec3 v) { return v.x || v.y || v.z; }

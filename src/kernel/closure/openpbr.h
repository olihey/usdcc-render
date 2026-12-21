// Adobe's OpenPBR BSDF (third_party/openpbr), the one surface closure of every material
// (docs/ARCHITECTURE.md §8). This header makes it compile in our kernels.
#pragma once

#include "kernel/compat/compat.h"

#if defined(__METAL_VERSION__)
// OpenPBR's MSL interop leaves out GLSL's component-wise comparisons, which MSL spells as
// operators.
template <typename T, int N>
inline vec<bool, N> equal(vec<T, N> a, vec<T, N> b) { return a == b; }
template <typename T, int N>
inline vec<bool, N> notEqual(vec<T, N> a, vec<T, N> b) { return a != b; }
template <typename T, int N>
inline vec<bool, N> greaterThan(vec<T, N> a, vec<T, N> b) { return a > b; }
template <typename T, int N>
inline vec<bool, N> greaterThanEqual(vec<T, N> a, vec<T, N> b) { return a >= b; }
template <typename T, int N>
inline vec<bool, N> lessThan(vec<T, N> a, vec<T, N> b) { return a < b; }
template <typename T, int N>
inline vec<bool, N> lessThanEqual(vec<T, N> a, vec<T, N> b) { return a <= b; }

// The features of the scene's materials, as function constants set when the pipeline is
// made; a kernel without them keeps every feature.
constant bool ucr_feature_coat_fuzz_fc [[function_constant(0)]];
constant bool ucr_feature_dispersion_fc [[function_constant(1)]];
constant bool ucr_feature_translucency_fc [[function_constant(2)]];
constant bool ucr_feature_metallic_fc [[function_constant(3)]];
constant bool ucr_feature_coat_fuzz =
    is_function_constant_defined(ucr_feature_coat_fuzz_fc) ? ucr_feature_coat_fuzz_fc : true;
constant bool ucr_feature_dispersion =
    is_function_constant_defined(ucr_feature_dispersion_fc) ? ucr_feature_dispersion_fc : true;
constant bool ucr_feature_translucency =
    is_function_constant_defined(ucr_feature_translucency_fc) ? ucr_feature_translucency_fc : true;
constant bool ucr_feature_metallic =
    is_function_constant_defined(ucr_feature_metallic_fc) ? ucr_feature_metallic_fc : true;
#else
// Instead of GLM's types, which OpenPBR's C++ side would take, ours (compat/vec.h).
#define GLM_VERSION 0
#define OPENPBR_USE_CUSTOM_VEC_TYPES 1
#if defined(UCR_TARGET_CUDA)
// Its C++ side, not the CUDA one it would pick by itself: that one is built on CUDA's float3 and
// macros named mix, all and any, which our types and functions cannot live beside.
#define OPENPBR_LANGUAGE_TARGET_CPP 1
#endif
#define ucr_feature_coat_fuzz true
#define ucr_feature_dispersion true
#define ucr_feature_translucency true
#define ucr_feature_metallic true
#endif

#define UCR_OPENPBR_FEATURE_EnableSheenAndCoat ucr_feature_coat_fuzz
#define UCR_OPENPBR_FEATURE_EnableDispersion ucr_feature_dispersion
#define UCR_OPENPBR_FEATURE_EnableTranslucency ucr_feature_translucency
#define UCR_OPENPBR_FEATURE_EnableMetallic ucr_feature_metallic
#define OPENPBR_GET_SPECIALIZATION_CONSTANT(name) UCR_OPENPBR_FEATURE_##name

#include "third_party/openpbr/openpbr.h"

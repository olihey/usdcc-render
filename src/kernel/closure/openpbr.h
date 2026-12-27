// Adobe's OpenPBR BSDF (third_party/openpbr), the one surface closure of every material
// (docs/ARCHITECTURE.md §8). This header makes it compile in our kernels, and compiles its upper
// layers a second time for the fast BSDF (kernel/closure/bsdf.h). The reference's files are as
// upstream has them.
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
#ifndef ucr_feature_coat_fuzz
#define ucr_feature_coat_fuzz true
#endif
#ifndef ucr_feature_dispersion
#define ucr_feature_dispersion true
#endif
#ifndef ucr_feature_translucency
#define ucr_feature_translucency true
#endif
#ifndef ucr_feature_metallic
#define ucr_feature_metallic true
#endif
#endif

#define UCR_OPENPBR_FEATURE_EnableSheenAndCoat ucr_feature_coat_fuzz
#define UCR_OPENPBR_FEATURE_EnableDispersion ucr_feature_dispersion
#define UCR_OPENPBR_FEATURE_EnableTranslucency ucr_feature_translucency
#define UCR_OPENPBR_FEATURE_EnableMetallic ucr_feature_metallic
// Parts OpenPBR has no switch for: they are left out by their inputs (kernel/closure/closure_call.h).
#define UCR_OPENPBR_FEATURE_Coat ucr_feature_coat_fuzz
#define UCR_OPENPBR_FEATURE_Fuzz ucr_feature_coat_fuzz
#define UCR_OPENPBR_FEATURE_ThinFilm ucr_feature_wavelengths
#define UCR_OPENPBR_FEATURE_ThinWalled true
#define OPENPBR_GET_SPECIALIZATION_CONSTANT(name) UCR_OPENPBR_FEATURE_##name

#if defined(__METAL_VERSION__)
// Every function of OpenPBR, and ours below, inlined. Left to itself the compiler keeps a function
// with two call sites out of line, and a call costs an Apple GPU far more than the code it saves:
// path guiding, which evaluates the BSDF a second time, took 191 ms a sample instead of 96 in a
// scene of glass (docs/BENCHMARKS.md). The compiled kernels are two to three times the size.
#pragma clang attribute push(__attribute__((always_inline)), apply_to = function)
// The reference alone, as it comes: the fast BSDF is not built for Metal yet.
#include "third_party/openpbr/openpbr.h"
#else
// What third_party/openpbr/openpbr.h includes, in its order, but for the layers from the prepared
// BSDF up (openpbr_api.h, impl/openpbr_bsdf.h, the fuzz and the coat), which hold the lobes below
// them by type. Those are compiled more than once, each time in a namespace of its own, since a call
// of one copy would else find another's function too, by its arguments' types:
//   ucr_reference  over the reference's lobes (impl/openpbr_aggregate_lobe.h): the reference, and
//                  what the names without a namespace mean everywhere else;
//   ucr_kind_0...  the fast BSDF, for each kind of material (kernel/closure/bsdf_kind.h).
#include "third_party/openpbr/openpbr_settings.h"

#include "third_party/openpbr/openpbr_data_constants.h"

#include "third_party/openpbr/interop/openpbr_interop.h"

#include "third_party/openpbr/openpbr_resolved_inputs.h"

#include "third_party/openpbr/openpbr_constants.h"

#include "third_party/openpbr/openpbr_diffuse_specular.h"

#include "third_party/openpbr/openpbr_bsdf_lobe_type.h"

#include "third_party/openpbr/openpbr_homogeneous_volume.h"

// What the upper layers include of the lower ones, so that none of it lands in a namespace.
#include "third_party/openpbr/openpbr_basis.h"

#include "third_party/openpbr/impl/openpbr_math.h"

#include "third_party/openpbr/impl/openpbr_sampling.h"

#include "third_party/openpbr/impl/openpbr_dispersion_utils.h"

#include "third_party/openpbr/impl/openpbr_volume_utils.h"

#include "third_party/openpbr/impl/openpbr_lobe_utils.h"

#include "third_party/openpbr/impl/openpbr_microfacet_multiple_scattering_data.h"

#include "third_party/openpbr/impl/openpbr_ior_reflection_coefficient.h"

#include "third_party/openpbr/impl/openpbr_vndf_microfacet_distribution.h"

#include "third_party/openpbr/impl/openpbr_aggregate_lobe.h"
#if !OPENPBR_USE_TEXTURE_LUTS
#include "third_party/openpbr/impl/data/openpbr_ltc_array.h"
#endif

namespace ucr_reference {
#include "third_party/openpbr/openpbr_api.h"
}  // namespace ucr_reference
using namespace ucr_reference;
#endif

// A surface with neither coat nor fuzz. OpenPBR nests its lobes, fuzz over coat over the base, and
// evaluates each layer whatever its weight: at weight 0 the two outer ones cost Metal a seventh of a
// sample and change nothing. Such a surface goes to the base lobes directly; the result is the one
// of the whole BSDF but for rounding. Only where the scene has coat or fuzz at all: without them
// OpenPBR leaves the layers out by itself.
ucr_device_fn bool ucr_openpbr_is_bare(ucr_private const OpenPBR_PreparedBsdf& prepared)
{
    return ucr_feature_coat_fuzz && prepared.fuzz_lobe.presence == 0.0f && prepared.fuzz_lobe.coating_lobe.presence == 0.0f;
}

// openpbr_eval, openpbr_pdf and openpbr_sample, with that shortcut: what Metal's kernels call
// (kernel/closure/closure_call.h). The others have the fast BSDF for it, and a reference without.
ucr_device_fn OpenPBR_DiffuseSpecular ucr_openpbr_eval(ucr_private const OpenPBR_PreparedBsdf& prepared, const vec3 wi)
{
    if (ucr_openpbr_is_bare(prepared))
        return openpbr_calculate_lobe_value(prepared.fuzz_lobe.coating_lobe.base_lobe, prepared.view_direction, wi);
    return openpbr_eval(prepared, wi);
}

ucr_device_fn float ucr_openpbr_pdf(ucr_private const OpenPBR_PreparedBsdf& prepared, const vec3 wi)
{
    if (ucr_openpbr_is_bare(prepared))
        return openpbr_calculate_lobe_pdf(prepared.fuzz_lobe.coating_lobe.base_lobe, prepared.view_direction, wi);
    return openpbr_pdf(prepared, wi);
}

ucr_device_fn void ucr_openpbr_sample(ucr_private const OpenPBR_PreparedBsdf& prepared, const vec3 rand, ucr_private vec3& wi,
                                      ucr_private OpenPBR_DiffuseSpecular& weight, ucr_private float& pdf,
                                      ucr_private OpenPBR_BsdfLobeType& lobe)
{
    if (ucr_openpbr_is_bare(prepared))
    {
        // As openpbr_sample has it: no sample is a pdf of 0.
        if (!openpbr_sample_lobe(prepared.fuzz_lobe.coating_lobe.base_lobe, rand, prepared.view_direction, wi, weight, pdf, lobe))
            pdf = 0.0f;
        return;
    }
    openpbr_sample(prepared, rand, wi, weight, pdf, lobe);
}

#if defined(__METAL_VERSION__)
#pragma clang attribute pop
#endif

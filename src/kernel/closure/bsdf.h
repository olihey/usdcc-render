// The surface closure of a hit, as the path tracer has it: asked once, for the value and the pdf
// towards a light and for a direction to go on in. There are two that compute it, and the render
// setting ucr:bsdf says which (docs/PERFORMANCE_PLAN.md, phase 3):
//
//   reference  Adobe's OpenPBR as it comes (third_party/openpbr): what is correct.
//   fast       the same lobes and formulas, put together by us so that a hit pays only for what its
//              material has: compiled once for each kind of material, with the parts (UCR_PART_*)
//              that kind has and no code for the others (kernel/closure/bsdf_kind.h), and within it
//              only the lobes that are not black (kernel/closure/openpbr_fast_aggregate.h). It draws
//              the reference's directions, and works out value and pdf once
//              (kernel/closure/openpbr_fast_sample.h). It has to give the reference's numbers but for
//              rounding, and tests/bsdf_test.cpp holds it to that. The default.
//
// Code a hit does not need is not free where it is compiled in: with coat, glass and metal in the
// scene, a kernel with one BSDF for all of them takes five times as long on plain materials.
//
// Both label their lobes alike, for light path expressions. Which one a kernel has is known when
// it is compiled where that can be (UCR_BSDF_ONE: 0 the reference, 1 the fast one): the OptiX
// kernels for a scene hold the one that was asked for (UCR_FEATURE_FAST_BSDF), and of the fast one
// the kinds of the scene's materials (device/scene_tables.h); those for every scene and Metal's hold
// the reference. Without UCR_BSDF_ONE a kernel has both, and reads which to use for each hit from
// the frame (UCR_FRAME_FAST_BSDF): the CPU's, which has the kinds below.
#pragma once

#include "kernel/closure/openpbr.h"
#include "kernel/closure/wavelength.h"
#include "kernel/material/material_types.h"
#include "kernel/scene/scene_types.h"
#include "kernel/util/bench.h"
#include "kernel/util/math.h"

#if defined(__METAL_VERSION__) && !defined(UCR_BSDF_ONE)
#define UCR_BSDF_ONE 0  // the fast one is not built for Metal yet
#endif

// Whether a hit's closure is the fast one, where the path tracer asks.
#ifdef UCR_BSDF_ONE
#define ucr_feature_fast_bsdf (UCR_BSDF_ONE != 0)
#else
#define ucr_feature_fast_bsdf ((params.flags & UCR_FRAME_FAST_BSDF) != 0u)
#endif

ucr_device_fn ucr_float3 ucr_slot3(ucr_private const float* s, int slot)
{
    return ucr_make_float3(s[slot], s[slot + 1], s[slot + 2]);
}

// What a path asks of a surface's closure at a hit, and what it gets.
#define UCR_CLOSURE_LIGHT 0x1u      // the value towards the light, toLight
#define UCR_CLOSURE_LIGHT_PDF 0x2u  // and the density of sampling that direction
#define UCR_CLOSURE_SAMPLE 0x4u     // a direction to go on in, for the random numbers u
#define UCR_CLOSURE_TOWARDS_U 0x8u  // the value and the density towards u, a direction chosen elsewhere
struct UcrClosureQuery
{
    ucr_float3 wo;
    ucr_float3 n, t, coatN, coatT;  // the frames of the base and the coat; n is outwards of a volume
    float handed;
    float minRoughness;
    ucr_float3 throughput;
    ucr_float3 rgbWavelengths;
    ucr_float3 toLight;
    float lightDiffuse, lightSpecular;  // the light's multipliers
    ucr_float3 u;
    uint32_t wanted;  // UCR_CLOSURE_*
#if defined(UCR_TARGET_METAL)
    float benchOne;  // ucr_bench_one, ucr_bench_runs and ucr_bench_always (kernel/util/bench.h)
    bool benchRuns, benchAlways;
#endif
};
struct UcrClosureResult
{
    ucr_float3 emission;
    OpenPBR_HomogeneousVolume volume;  // the medium behind the surface
    OpenPBR_DiffuseSpecular light;     // the BSDF times the cosine, with the light's multipliers
    float lightPdf;                    // set where light is not black
    ucr_float3 wi;
    OpenPBR_DiffuseSpecular scattered;  // the BSDF times the cosine over the pdf; towards u without the pdf
    float pdf;                          // 0: no direction
    OpenPBR_BsdfLobeType lobe;
};

// The reference, over the parts the scene has.
#define UCR_CLOSURE_FN ucr_device_fn
#if defined(__METAL_VERSION__)
// Inlined, as OpenPBR is (kernel/closure/openpbr.h says why).
#pragma clang attribute push(__attribute__((always_inline)), apply_to = function)
#include "kernel/closure/closure_call.h"
#pragma clang attribute pop
#else
namespace ucr_reference {
#include "kernel/closure/closure_call.h"
}  // namespace ucr_reference
#endif

#if !defined(UCR_BSDF_ONE) || UCR_BSDF_ONE
// The kinds of material the fast BSDF is compiled for: UCR_BSDF_KINDS of them, up to 8, with the
// parts of each in UCR_BSDF_KIND_0 and on. A hit goes to the first that has every part it needs, so
// the ones with less come first, and between them they cover every material.
#ifndef UCR_BSDF_KINDS
#define UCR_BSDF_KINDS 7
#define UCR_BSDF_KIND_0 0u
#define UCR_BSDF_KIND_1 UCR_PART_METAL
#define UCR_BSDF_KIND_2 UCR_PART_TRANSLUCENCY
#define UCR_BSDF_KIND_3 UCR_PART_COAT
#define UCR_BSDF_KIND_4 (UCR_PART_COAT | UCR_PART_METAL)
#define UCR_BSDF_KIND_5 (UCR_PART_COAT | UCR_PART_TRANSLUCENCY | UCR_PART_METAL)
#define UCR_BSDF_KIND_6 UCR_PART_ALL
#endif
#define UCR_BSDF_KIND ucr_kind_0
#define UCR_BSDF_KIND_PARTS UCR_BSDF_KIND_0
#include "kernel/closure/bsdf_kind.h"
#if UCR_BSDF_KINDS > 1
#define UCR_BSDF_KIND ucr_kind_1
#define UCR_BSDF_KIND_PARTS UCR_BSDF_KIND_1
#include "kernel/closure/bsdf_kind.h"
#endif
#if UCR_BSDF_KINDS > 2
#define UCR_BSDF_KIND ucr_kind_2
#define UCR_BSDF_KIND_PARTS UCR_BSDF_KIND_2
#include "kernel/closure/bsdf_kind.h"
#endif
#if UCR_BSDF_KINDS > 3
#define UCR_BSDF_KIND ucr_kind_3
#define UCR_BSDF_KIND_PARTS UCR_BSDF_KIND_3
#include "kernel/closure/bsdf_kind.h"
#endif
#if UCR_BSDF_KINDS > 4
#define UCR_BSDF_KIND ucr_kind_4
#define UCR_BSDF_KIND_PARTS UCR_BSDF_KIND_4
#include "kernel/closure/bsdf_kind.h"
#endif
#if UCR_BSDF_KINDS > 5
#define UCR_BSDF_KIND ucr_kind_5
#define UCR_BSDF_KIND_PARTS UCR_BSDF_KIND_5
#include "kernel/closure/bsdf_kind.h"
#endif
#if UCR_BSDF_KINDS > 6
#define UCR_BSDF_KIND ucr_kind_6
#define UCR_BSDF_KIND_PARTS UCR_BSDF_KIND_6
#include "kernel/closure/bsdf_kind.h"
#endif
#if UCR_BSDF_KINDS > 7
#define UCR_BSDF_KIND ucr_kind_7
#define UCR_BSDF_KIND_PARTS UCR_BSDF_KIND_7
#include "kernel/closure/bsdf_kind.h"
#endif

// The parts a hit needs, by its slots. A part whose weight is zero changes nothing.
ucr_device_fn uint32_t ucr_closure_parts(ucr_private const float* s)
{
    uint32_t parts = 0u;
    if (s[UCR_SLOT_COAT_WEIGHT] != 0.0f)
        parts |= UCR_PART_COAT;
    if (s[UCR_SLOT_FUZZ_WEIGHT] != 0.0f)
        parts |= UCR_PART_FUZZ;
    if (s[UCR_SLOT_TRANSMISSION_WEIGHT] != 0.0f || s[UCR_SLOT_SUBSURFACE_WEIGHT] != 0.0f)
        parts |= UCR_PART_TRANSLUCENCY;
    if (s[UCR_SLOT_TRANSMISSION_DISPERSION_SCALE] != 0.0f)
        parts |= UCR_PART_DISPERSION;  // also of what an opaque surface reflects
    if (s[UCR_SLOT_BASE_METALNESS] != 0.0f)
        parts |= UCR_PART_METAL;
    if (s[UCR_SLOT_THIN_FILM_WEIGHT] != 0.0f)
        parts |= UCR_PART_THIN_FILM;
    if (s[UCR_SLOT_GEOMETRY_THIN_WALLED] != 0.0f)
        parts |= UCR_PART_THIN_WALLED;
    return parts;
}

ucr_device_fn void ucr_closure_by_kind(ucr_private const float* slots, ucr_private const UcrClosureQuery& query,
                                       ucr_private UcrClosureResult& result)
{
    const uint32_t parts = ucr_closure_parts(slots);
    if (UCR_BSDF_KINDS == 1 || (parts & ~uint32_t(UCR_BSDF_KIND_0)) == 0u)
        return ucr_kind_0::ucr_closure(slots, query, result);
#if UCR_BSDF_KINDS > 1
    if (UCR_BSDF_KINDS == 2 || (parts & ~uint32_t(UCR_BSDF_KIND_1)) == 0u)
        return ucr_kind_1::ucr_closure(slots, query, result);
#endif
#if UCR_BSDF_KINDS > 2
    if (UCR_BSDF_KINDS == 3 || (parts & ~uint32_t(UCR_BSDF_KIND_2)) == 0u)
        return ucr_kind_2::ucr_closure(slots, query, result);
#endif
#if UCR_BSDF_KINDS > 3
    if (UCR_BSDF_KINDS == 4 || (parts & ~uint32_t(UCR_BSDF_KIND_3)) == 0u)
        return ucr_kind_3::ucr_closure(slots, query, result);
#endif
#if UCR_BSDF_KINDS > 4
    if (UCR_BSDF_KINDS == 5 || (parts & ~uint32_t(UCR_BSDF_KIND_4)) == 0u)
        return ucr_kind_4::ucr_closure(slots, query, result);
#endif
#if UCR_BSDF_KINDS > 5
    if (UCR_BSDF_KINDS == 6 || (parts & ~uint32_t(UCR_BSDF_KIND_5)) == 0u)
        return ucr_kind_5::ucr_closure(slots, query, result);
#endif
#if UCR_BSDF_KINDS > 6
    if (UCR_BSDF_KINDS == 7 || (parts & ~uint32_t(UCR_BSDF_KIND_6)) == 0u)
        return ucr_kind_6::ucr_closure(slots, query, result);
#endif
#if UCR_BSDF_KINDS > 7
    if (UCR_BSDF_KINDS == 8 || (parts & ~uint32_t(UCR_BSDF_KIND_7)) == 0u)
        return ucr_kind_7::ucr_closure(slots, query, result);
#endif
}
#endif

// The closure of a hit whose material has slots: by the fast BSDF or the reference.
ucr_device_fn void ucr_closure_at(bool fast, ucr_private const float* slots, ucr_private const UcrClosureQuery& query,
                                  ucr_private UcrClosureResult& result)
{
#if !defined(UCR_BSDF_ONE) || UCR_BSDF_ONE
    if (fast)
        return ucr_closure_by_kind(slots, query, result);
#endif
#if !defined(UCR_BSDF_ONE) || !UCR_BSDF_ONE
    ucr_closure(slots, query, result);
#endif
}

// The surface closure of a hit as the path tracer has it: prepared once for a view direction, then
// asked for values, pdfs and one sample. There are two that compute it, and the render setting
// ucr:bsdf says which (docs/PERFORMANCE_PLAN.md, phase 3):
//
//   reference  Adobe's OpenPBR as it comes (third_party/openpbr): what is correct.
//   fast       the same lobes and formulas, put together by us so that a hit pays only for the
//              lobes its material has (kernel/closure/openpbr_fast_aggregate.h). It has to give
//              the reference's numbers, and tests/bsdf_test.cpp holds it to that. The default.
//
// Both label their lobes alike, for light path expressions. Which one a kernel has is known when
// it is compiled where that can be (UCR_BSDF_ONE: 0 the reference, 1 the fast one): the OptiX
// kernels for a scene hold the one that was asked for (UCR_FEATURE_FAST_BSDF), those for every
// scene and Metal's the reference. Such a kernel has one prepared BSDF, of that one's own type: a
// struct with both in it is 1.5 KB that an OptiX thread carries across every trace. Without
// UCR_BSDF_ONE a kernel has both, and reads which to use for each hit from the frame
// (UCR_FRAME_FAST_BSDF): the CPU's.
#pragma once

#include "kernel/closure/openpbr.h"
#include "kernel/scene/scene_types.h"

#if defined(__METAL_VERSION__) && !defined(UCR_BSDF_ONE)
#define UCR_BSDF_ONE 0  // the fast one is not built for Metal yet (kernel/closure/openpbr.h)
#endif

#ifdef UCR_BSDF_ONE

// Whether a hit's closure is the fast one, where the path tracer asks.
#define ucr_feature_fast_bsdf (UCR_BSDF_ONE != 0)
#if defined(__METAL_VERSION__)
#define UCR_BSDF(name) name
#elif UCR_BSDF_ONE
#define UCR_BSDF(name) ucr_fast::name
#else
#define UCR_BSDF(name) ucr_reference::name
#endif

typedef UCR_BSDF(OpenPBR_PreparedBsdf) UcrBsdf;

// The closure of inputs seen from wo, as openpbr_prepare has its arguments.
ucr_device_fn UcrBsdf ucr_bsdf_prepare(bool, ucr_private const OpenPBR_ResolvedInputs& inputs, ucr_float3 throughput,
                                       ucr_float3 rgbWavelengths, float exteriorIor, ucr_float3 wo)
{
    return UCR_BSDF(openpbr_prepare)(inputs, throughput, rgbWavelengths, exteriorIor, wo);
}

// What the surface emits towards wo, and the medium behind it.
ucr_device_fn ucr_float3 ucr_bsdf_emission(ucr_private const UcrBsdf& bsdf)
{
    return bsdf.emission;
}

ucr_device_fn OpenPBR_HomogeneousVolume ucr_bsdf_volume(ucr_private const UcrBsdf& bsdf)
{
    return bsdf.volume;
}

// The BSDF times the cosine for light from wi, its diffuse and specular parts.
ucr_device_fn OpenPBR_DiffuseSpecular ucr_bsdf_eval(ucr_private const UcrBsdf& bsdf, ucr_float3 wi)
{
    return UCR_BSDF(openpbr_eval)(bsdf, wi);
}

// The density with which ucr_bsdf_sample picks wi.
ucr_device_fn float ucr_bsdf_pdf(ucr_private const UcrBsdf& bsdf, ucr_float3 wi)
{
    return UCR_BSDF(openpbr_pdf)(bsdf, wi);
}

// A direction for three random numbers, with its weight (BSDF times cosine over pdf), its pdf (0:
// no sample) and the lobe it came from.
ucr_device_fn void ucr_bsdf_sample(ucr_private const UcrBsdf& bsdf, ucr_float3 u, ucr_private ucr_float3& wi,
                                   ucr_private OpenPBR_DiffuseSpecular& weight, ucr_private float& pdf,
                                   ucr_private OpenPBR_BsdfLobeType& lobe)
{
    UCR_BSDF(openpbr_sample)(bsdf, u, wi, weight, pdf, lobe);
}

#undef UCR_BSDF

#else

#define ucr_feature_fast_bsdf ((params.flags & UCR_FRAME_FAST_BSDF) != 0u)

// One of the two is prepared; the other is not touched.
struct UcrBsdf
{
    ucr_reference::OpenPBR_PreparedBsdf reference;
    ucr_fast::OpenPBR_PreparedBsdf fast;
    bool isFast;
};

ucr_device_fn UcrBsdf ucr_bsdf_prepare(bool fast, const OpenPBR_ResolvedInputs& inputs, ucr_float3 throughput,
                                       ucr_float3 rgbWavelengths, float exteriorIor, ucr_float3 wo)
{
    UcrBsdf bsdf;
    bsdf.isFast = fast;
    if (fast)
        bsdf.fast = ucr_fast::openpbr_prepare(inputs, throughput, rgbWavelengths, exteriorIor, wo);
    else
        bsdf.reference = ucr_reference::openpbr_prepare(inputs, throughput, rgbWavelengths, exteriorIor, wo);
    return bsdf;
}

ucr_device_fn ucr_float3 ucr_bsdf_emission(const UcrBsdf& bsdf)
{
    return bsdf.isFast ? bsdf.fast.emission : bsdf.reference.emission;
}

ucr_device_fn OpenPBR_HomogeneousVolume ucr_bsdf_volume(const UcrBsdf& bsdf)
{
    return bsdf.isFast ? bsdf.fast.volume : bsdf.reference.volume;
}

ucr_device_fn OpenPBR_DiffuseSpecular ucr_bsdf_eval(const UcrBsdf& bsdf, ucr_float3 wi)
{
    return bsdf.isFast ? ucr_fast::openpbr_eval(bsdf.fast, wi) : ucr_reference::openpbr_eval(bsdf.reference, wi);
}

ucr_device_fn float ucr_bsdf_pdf(const UcrBsdf& bsdf, ucr_float3 wi)
{
    return bsdf.isFast ? ucr_fast::openpbr_pdf(bsdf.fast, wi) : ucr_reference::openpbr_pdf(bsdf.reference, wi);
}

ucr_device_fn void ucr_bsdf_sample(const UcrBsdf& bsdf, ucr_float3 u, ucr_float3& wi, OpenPBR_DiffuseSpecular& weight,
                                   float& pdf, OpenPBR_BsdfLobeType& lobe)
{
    if (bsdf.isFast)
        ucr_fast::openpbr_sample(bsdf.fast, u, wi, weight, pdf, lobe);
    else
        ucr_reference::openpbr_sample(bsdf.reference, u, wi, weight, pdf, lobe);
}

#endif

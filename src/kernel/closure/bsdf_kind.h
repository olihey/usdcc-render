// The fast BSDF for one kind of material: OpenPBR with the parts in UCR_BSDF_KIND_PARTS (UCR_PART_*)
// and no code for the others, in a namespace of its own, UCR_BSDF_KIND. It takes both names away
// again.
//
// Included by kernel/closure/bsdf.h once for each kind a kernel has, so without a guard. Of the
// reference's files the ones from the specular lobe up are compiled again, unchanged: they go by the
// parts, or hold by type what does. In the place of the reference's aggregate of the base lobes
// comes openpbr_fast_aggregate.h, which leaves out the lobes a material lacks.
#undef UCR_OPENPBR_FEATURE_EnableSheenAndCoat
#undef UCR_OPENPBR_FEATURE_EnableDispersion
#undef UCR_OPENPBR_FEATURE_EnableTranslucency
#undef UCR_OPENPBR_FEATURE_EnableMetallic
#undef UCR_OPENPBR_FEATURE_Coat
#undef UCR_OPENPBR_FEATURE_Fuzz
#undef UCR_OPENPBR_FEATURE_ThinFilm
#undef UCR_OPENPBR_FEATURE_ThinWalled
#define UCR_OPENPBR_FEATURE_EnableSheenAndCoat (((UCR_BSDF_KIND_PARTS) & (UCR_PART_COAT | UCR_PART_FUZZ)) != 0u)
#define UCR_OPENPBR_FEATURE_EnableDispersion (((UCR_BSDF_KIND_PARTS) & UCR_PART_DISPERSION) != 0u)
#define UCR_OPENPBR_FEATURE_EnableTranslucency (((UCR_BSDF_KIND_PARTS) & UCR_PART_TRANSLUCENCY) != 0u)
#define UCR_OPENPBR_FEATURE_EnableMetallic (((UCR_BSDF_KIND_PARTS) & UCR_PART_METAL) != 0u)
#define UCR_OPENPBR_FEATURE_Coat (((UCR_BSDF_KIND_PARTS) & UCR_PART_COAT) != 0u)
#define UCR_OPENPBR_FEATURE_Fuzz (((UCR_BSDF_KIND_PARTS) & UCR_PART_FUZZ) != 0u)
#define UCR_OPENPBR_FEATURE_ThinFilm (((UCR_BSDF_KIND_PARTS) & UCR_PART_THIN_FILM) != 0u)
#define UCR_OPENPBR_FEATURE_ThinWalled (((UCR_BSDF_KIND_PARTS) & UCR_PART_THIN_WALLED) != 0u)

// A kind with a coat, fuzz or light passing through is a function that is called, where calls are
// (compat/cuda.h): what it needs is then no part of what a thread carries. The others are small
// enough that a call would cost more.
#undef UCR_CLOSURE_FN
#if ((UCR_BSDF_KIND_PARTS) & UCR_PARTS_CALLED) != 0u
#define UCR_CLOSURE_FN ucr_device_call_fn
#else
#define UCR_CLOSURE_FN ucr_device_fn
#endif

#undef OPENPBR_REFLECTION_TRANSMISSION_COEFFICIENT_STRUCTS_H
#undef OPENPBR_REFLECTION_TRANSMISSION_COEFFICIENTS_H
#undef OPENPBR_COMPREHENSIVE_MICROFACET_LOBE_H
#undef OPENPBR_COATING_LOBE_H
#undef OPENPBR_FUZZ_LOBE_H
#undef OPENPBR_BSDF_H
#undef OPENPBR_API_H

namespace UCR_BSDF_KIND {
#include "third_party/openpbr/impl/openpbr_comprehensive_microfacet_lobe.h"

#include "kernel/closure/openpbr_fast_aggregate.h"

#include "third_party/openpbr/openpbr_api.h"

#include "kernel/closure/closure_call.h"
}  // namespace UCR_BSDF_KIND

#undef UCR_BSDF_KIND
#undef UCR_BSDF_KIND_PARTS

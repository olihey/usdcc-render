// Adobe's OpenPBR as it comes, with its switches as UCR_BSDF_KIND_PARTS says, in the namespace
// UCR_BSDF_KIND: what kernel/closure/bsdf_kind.h is with the fast BSDF's base lobes. The switches are
// still the ones that file defines, by UCR_BSDF_KIND_PARTS. Included by bsdf_against_reference.h.
#undef OPENPBR_REFLECTION_TRANSMISSION_COEFFICIENT_STRUCTS_H
#undef OPENPBR_REFLECTION_TRANSMISSION_COEFFICIENTS_H
#undef OPENPBR_COMPREHENSIVE_MICROFACET_LOBE_H
#undef OPENPBR_AGGREGATE_LOBE_H
#undef OPENPBR_COATING_LOBE_H
#undef OPENPBR_FUZZ_LOBE_H
#undef OPENPBR_BSDF_H
#undef OPENPBR_API_H
// Ours leaves the fuzz out of a kind without it; the reference has no way to.
#undef UCR_OPENPBR_FEATURE_Fuzz
#define UCR_OPENPBR_FEATURE_Fuzz UCR_OPENPBR_FEATURE_EnableSheenAndCoat
#undef UCR_CLOSURE_FN
#define UCR_CLOSURE_FN ucr_device_fn

namespace UCR_BSDF_KIND {
#include "third_party/openpbr/openpbr_api.h"

#include "kernel/closure/closure_call.h"
}  // namespace UCR_BSDF_KIND

#undef UCR_BSDF_KIND
#undef UCR_BSDF_KIND_PARTS

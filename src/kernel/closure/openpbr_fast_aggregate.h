/***************************************************************************
 * Copyright 2026 Adobe
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 ***************************************************************************/

// This file is derived from impl/openpbr_aggregate_lobe.h of Adobe's OpenPBR BSDF, under the licence
// above (third_party/openpbr/LICENSE), and changed: see below.
//
// The base lobes of the fast BSDF (kernel/closure/bsdf.h): what third_party/openpbr's
// impl/openpbr_aggregate_lobe.h is to the reference. The six lobes are the reference's own, and so
// is every formula; a lobe whose colour is zero for a material is neither set up nor walked.
// Such a lobe weighs nothing, is never sampled and adds zero to a value and to a pdf, so the
// numbers are the reference's: tests/bsdf_test.cpp holds them to that.
//
// Included by kernel/closure/openpbr.h inside namespace ucr_fast, in the place of the reference's
// aggregate, with the reference's layers above it (coat, fuzz, prepare) compiled around it a second
// time, unchanged. The names are the ones those layers call. When the reference's aggregate changes
// upstream, this follows it: the order of the lobes and of the sums is the same on purpose.

// A lobe of the reference's and whether the material has it.
struct UcrFastDielectricMmsLobe
{
    OpenPBR_DielectricMicrofacetMultipleScatteringLobe lobe;
    bool present;
};
struct UcrFastMetalMmsLobe
{
    OpenPBR_MetalMicrofacetMultipleScatteringLobe lobe;
    bool present;
};
struct UcrFastDiffuseLobe
{
    OpenPBR_EnergyConservingRoughDiffuseLobe lobe;
    bool present;
};
struct UcrFastThinWallSpecularTransLobe
{
    OpenPBR_ThinWallSpecularTransmissionLobe lobe;
    bool present;
};
struct UcrFastThinWallDiffuseTransLobe
{
    OpenPBR_ThinWallDiffuseTransmissionLobe lobe;
    bool present;
};

struct OpenPBR_AggregateLobe
{
    OpenPBR_ComprehensiveMicrofacetReflectionTransmissionLobe specular_lobe;
    UcrFastDielectricMmsLobe dielectric_mms_lobe;
    UcrFastMetalMmsLobe metal_mms_lobe;
    UcrFastDiffuseLobe diffuse_lobe;
    UcrFastThinWallSpecularTransLobe thin_wall_specular_trans_lobe;
    UcrFastThinWallDiffuseTransLobe thin_wall_diffuse_trans_lobe;

    float lobe_weights[OpenPBR_NumBaseLobes];  // zero for a lobe that is not there
};

ucr_device_fn bool ucr_fast_has_colour(const vec3 colour)
{
    return colour.x != 0.0f || colour.y != 0.0f || colour.z != 0.0f;
}

// What the reference's prepare calls for each lobe, with the reference's arguments.

ucr_device_fn void openpbr_initialize_lobe(UcrFastDielectricMmsLobe& lobe, const vec3 normal_ff, const vec3 view_direction,
                                           const float alpha, const float eta_t_over_eta_i, const vec3 scale_refl,
                                           const vec3 scale_trans)
{
    lobe.present = ucr_fast_has_colour(scale_refl) || ucr_fast_has_colour(scale_trans);
    if (lobe.present)
        openpbr_initialize_lobe(lobe.lobe, normal_ff, view_direction, alpha, eta_t_over_eta_i, scale_refl, scale_trans);
}

ucr_device_fn void openpbr_initialize_lobe(UcrFastMetalMmsLobe& lobe, const vec3 normal_ff, const vec3 view_direction,
                                           const float alpha, const vec3 scale)
{
    lobe.present = ucr_fast_has_colour(scale);
    if (lobe.present)
        openpbr_initialize_lobe(lobe.lobe, normal_ff, view_direction, alpha, scale);
}

ucr_device_fn void openpbr_initialize_lobe(UcrFastDiffuseLobe& lobe, const vec3 normal_ff, const vec3 view_direction,
                                           const vec3 diffuse_albedo, const float diffuse_roughness,
                                           const float specular_alpha, const float specular_eta_t_over_eta_i)
{
    lobe.present = ucr_fast_has_colour(diffuse_albedo);
    if (lobe.present)
        openpbr_initialize_lobe(lobe.lobe, normal_ff, view_direction, diffuse_albedo, diffuse_roughness, specular_alpha,
                                specular_eta_t_over_eta_i);
}

ucr_device_fn void openpbr_initialize_lobe(UcrFastThinWallSpecularTransLobe& lobe, const vec3 normal_ff,
                                           const OpenPBR_AnisotropicGGXSmithVNDFMicrofacetDistribution microfacet_distr,
                                           const vec3 trans_color)
{
    lobe.present = ucr_feature_thin_walled && ucr_fast_has_colour(trans_color);
    if (lobe.present)
        openpbr_initialize_lobe(lobe.lobe, normal_ff, microfacet_distr, trans_color);
}

ucr_device_fn void openpbr_initialize_lobe(UcrFastThinWallDiffuseTransLobe& lobe, const vec3 normal_ff,
                                           const vec3 view_direction, const vec3 diffuse_albedo,
                                           const float diffuse_roughness, const float specular_alpha,
                                           const float specular_eta_t_over_eta_i)
{
    lobe.present = ucr_feature_thin_walled && ucr_fast_has_colour(diffuse_albedo);
    if (lobe.present)
        openpbr_initialize_lobe(lobe.lobe, normal_ff, view_direction, diffuse_albedo, diffuse_roughness, specular_alpha,
                                specular_eta_t_over_eta_i);
}

// The specular lobe is always there. The two that the reference has by feature are there by
// feature and by material, and so are the two of a thin wall: a kernel that knows its scene has
// no thin-walled material (ucr_feature_thin_walled) has no code for them, which is worth more on
// a GPU than not running it.
#define UCR_FAST_THIN_WALL(member) (ucr_feature_thin_walled && (member).present)
#define UCR_FAST_DIELECTRIC_MMS(aggregate) \
    (OPENPBR_GET_SPECIALIZATION_CONSTANT(EnableTranslucency) && (aggregate).dielectric_mms_lobe.present)
#define UCR_FAST_METAL_MMS(aggregate) (OPENPBR_GET_SPECIALIZATION_CONSTANT(EnableMetallic) && (aggregate).metal_mms_lobe.present)

// Assumes that child lobes have already been initialized.
ucr_device_fn void openpbr_initialize_lobe(OpenPBR_AggregateLobe& lobe, const vec3 view_direction, const vec3 path_throughput)
{
    lobe.lobe_weights[OpenPBR_SpecularLobeIndex] =
        openpbr_estimate_lobe_contribution(lobe.specular_lobe, view_direction, path_throughput);
    lobe.lobe_weights[OpenPBR_DielectricMMSLobeIndex] =
        UCR_FAST_DIELECTRIC_MMS(lobe)
            ? openpbr_estimate_lobe_contribution(lobe.dielectric_mms_lobe.lobe, view_direction, path_throughput)
            : 0.0f;
    lobe.lobe_weights[OpenPBR_MetalMMSLobeIndex] =
        UCR_FAST_METAL_MMS(lobe) ? openpbr_estimate_lobe_contribution(lobe.metal_mms_lobe.lobe, view_direction, path_throughput)
                                 : 0.0f;
    lobe.lobe_weights[OpenPBR_DiffuseLobeIndex] =
        lobe.diffuse_lobe.present ? openpbr_estimate_lobe_contribution(lobe.diffuse_lobe.lobe, view_direction, path_throughput)
                                  : 0.0f;
    lobe.lobe_weights[OpenPBR_ThinWallSpecularTransLobeIndex] =
        UCR_FAST_THIN_WALL(lobe.thin_wall_specular_trans_lobe)
            ? openpbr_estimate_lobe_contribution(lobe.thin_wall_specular_trans_lobe.lobe, view_direction, path_throughput)
            : 0.0f;
    lobe.lobe_weights[OpenPBR_ThinWallDiffuseTransLobeIndex] =
        UCR_FAST_THIN_WALL(lobe.thin_wall_diffuse_trans_lobe)
            ? openpbr_estimate_lobe_contribution(lobe.thin_wall_diffuse_trans_lobe.lobe, view_direction, path_throughput)
            : 0.0f;
}

// The lobe a random number picks, as the reference picks it: in the same order, from the same sums.
ucr_device_fn int openpbr_select_lobe(const OpenPBR_AggregateLobe& lobe, float& rand, float& selected_lobe_weight,
                                      float& total_weight)
{
    total_weight = 0.0f;
    for (int lobe_index = 0; lobe_index < OpenPBR_NumBaseLobes; ++lobe_index)
        total_weight += lobe.lobe_weights[lobe_index];

    // Zero, subnormal or the smallest normal float: no sample (the reference says why).
    if (total_weight <= OpenPBR_FloatMin)
    {
        selected_lobe_weight = 0.0f;
        return OpenPBR_InvalidLobeIndex;
    }

    rand *= total_weight;

    float weight_so_far = 0.0f;
    for (int lobe_index = 0; lobe_index < OpenPBR_NumBaseLobes - 1; ++lobe_index)
    {
        selected_lobe_weight = lobe.lobe_weights[lobe_index];
        if (rand < weight_so_far + selected_lobe_weight)
        {
            rand = (rand - weight_so_far) / selected_lobe_weight;
            openpbr_clamp_remapped_random_number(rand);
            return lobe_index;
        }
        weight_so_far += selected_lobe_weight;
    }

    selected_lobe_weight = lobe.lobe_weights[OpenPBR_NumBaseLobes - 1];
    rand = (rand - weight_so_far) / selected_lobe_weight;
    openpbr_clamp_remapped_random_number(rand);
    return OpenPBR_NumBaseLobes - 1;
}

ucr_device_fn OpenPBR_BsdfLobeType openpbr_get_lobe_type(const OpenPBR_AggregateLobe& lobe)
{
    OpenPBR_BsdfLobeType result = OpenPBR_BsdfLobeTypeNone;

    result |= openpbr_get_lobe_type(lobe.specular_lobe);
    if (OPENPBR_GET_SPECIALIZATION_CONSTANT(EnableTranslucency))
        result |= openpbr_get_lobe_type(lobe.dielectric_mms_lobe.lobe);
    if (OPENPBR_GET_SPECIALIZATION_CONSTANT(EnableMetallic))
        result |= openpbr_get_lobe_type(lobe.metal_mms_lobe.lobe);
    result |= openpbr_get_lobe_type(lobe.diffuse_lobe.lobe);
    result |= openpbr_get_lobe_type(lobe.thin_wall_specular_trans_lobe.lobe);
    result |= openpbr_get_lobe_type(lobe.thin_wall_diffuse_trans_lobe.lobe);

    return result;
}

// The value and the pdf of every lobe but one (skip: its index, or none), added to what is there.
// One walk for the two, which the sampling below wants together.
ucr_device_fn void ucr_fast_add_lobes(const OpenPBR_AggregateLobe& lobe, const vec3 view_direction,
                                      const vec3 light_direction, const int skip, const bool with_value,
                                      const bool with_pdf, OpenPBR_DiffuseSpecular& value, float& pdf)
{
    if (skip != OpenPBR_SpecularLobeIndex)
    {
        if (with_value)
            value = openpbr_add_diffuse_specular(
                value, openpbr_calculate_lobe_value(lobe.specular_lobe, view_direction, light_direction));
        if (with_pdf)
            pdf += lobe.lobe_weights[OpenPBR_SpecularLobeIndex] *
                   openpbr_calculate_lobe_pdf(lobe.specular_lobe, view_direction, light_direction);
    }
    if (UCR_FAST_DIELECTRIC_MMS(lobe) && skip != OpenPBR_DielectricMMSLobeIndex)
    {
        if (with_value)
            value = openpbr_add_diffuse_specular(
                value, openpbr_calculate_lobe_value(lobe.dielectric_mms_lobe.lobe, view_direction, light_direction));
        if (with_pdf)
            pdf += lobe.lobe_weights[OpenPBR_DielectricMMSLobeIndex] *
                   openpbr_calculate_lobe_pdf(lobe.dielectric_mms_lobe.lobe, view_direction, light_direction);
    }
    if (UCR_FAST_METAL_MMS(lobe) && skip != OpenPBR_MetalMMSLobeIndex)
    {
        if (with_value)
            value = openpbr_add_diffuse_specular(
                value, openpbr_calculate_lobe_value(lobe.metal_mms_lobe.lobe, view_direction, light_direction));
        if (with_pdf)
            pdf += lobe.lobe_weights[OpenPBR_MetalMMSLobeIndex] *
                   openpbr_calculate_lobe_pdf(lobe.metal_mms_lobe.lobe, view_direction, light_direction);
    }
    if (lobe.diffuse_lobe.present && skip != OpenPBR_DiffuseLobeIndex)
    {
        if (with_value)
            value = openpbr_add_diffuse_specular(
                value, openpbr_calculate_lobe_value(lobe.diffuse_lobe.lobe, view_direction, light_direction));
        if (with_pdf)
            pdf += lobe.lobe_weights[OpenPBR_DiffuseLobeIndex] *
                   openpbr_calculate_lobe_pdf(lobe.diffuse_lobe.lobe, view_direction, light_direction);
    }
    if (UCR_FAST_THIN_WALL(lobe.thin_wall_specular_trans_lobe) && skip != OpenPBR_ThinWallSpecularTransLobeIndex)
    {
        if (with_value)
            value = openpbr_add_diffuse_specular(
                value, openpbr_calculate_lobe_value(lobe.thin_wall_specular_trans_lobe.lobe, view_direction, light_direction));
        if (with_pdf)
            pdf += lobe.lobe_weights[OpenPBR_ThinWallSpecularTransLobeIndex] *
                   openpbr_calculate_lobe_pdf(lobe.thin_wall_specular_trans_lobe.lobe, view_direction, light_direction);
    }
    if (UCR_FAST_THIN_WALL(lobe.thin_wall_diffuse_trans_lobe) && skip != OpenPBR_ThinWallDiffuseTransLobeIndex)
    {
        if (with_value)
            value = openpbr_add_diffuse_specular(
                value, openpbr_calculate_lobe_value(lobe.thin_wall_diffuse_trans_lobe.lobe, view_direction, light_direction));
        if (with_pdf)
            pdf += lobe.lobe_weights[OpenPBR_ThinWallDiffuseTransLobeIndex] *
                   openpbr_calculate_lobe_pdf(lobe.thin_wall_diffuse_trans_lobe.lobe, view_direction, light_direction);
    }
}

ucr_device_fn OpenPBR_DiffuseSpecular openpbr_calculate_lobe_value(const OpenPBR_AggregateLobe& lobe, const vec3 view_direction,
                                                                   const vec3 light_direction)
{
    OpenPBR_DiffuseSpecular result = openpbr_make_zero_diffuse_specular();
    float unused = 0.0f;
    ucr_fast_add_lobes(lobe, view_direction, light_direction, OpenPBR_InvalidLobeIndex, true, false, result, unused);
    return result;
}

ucr_device_fn float openpbr_estimate_lobe_contribution(const OpenPBR_AggregateLobe& lobe, const vec3 view_direction,
                                                       const vec3 path_throughput)
{
    float result = 0.0f;
    for (int lobe_index = 0; lobe_index < OpenPBR_NumBaseLobes; ++lobe_index)
        result += lobe.lobe_weights[lobe_index];
    return result;
}

ucr_device_fn float openpbr_calculate_lobe_pdf(const OpenPBR_AggregateLobe& lobe, const vec3 view_direction,
                                               const vec3 light_direction)
{
    OpenPBR_DiffuseSpecular unused = openpbr_make_zero_diffuse_specular();
    float sum = 0.0f;
    ucr_fast_add_lobes(lobe, view_direction, light_direction, OpenPBR_InvalidLobeIndex, false, true, unused, sum);
    const float total_weight = openpbr_estimate_lobe_contribution(lobe, view_direction, vec3(1.0f));
    return total_weight > 0.0f ? sum / total_weight : 0.0f;
}

// Given a view direction, sample a light direction, evaluate the throughput and pdf for this
// direction, and return whether a sample was successfully generated. Output arguments are only
// set when the function returns true.
ucr_device_fn bool openpbr_sample_lobe(const OpenPBR_AggregateLobe& lobe, const vec3 rand, const vec3 view_direction,
                                       vec3& light_direction, OpenPBR_DiffuseSpecular& weight, float& pdf,
                                       OpenPBR_BsdfLobeType& sampled_type)
{
    float rand_x = rand.x;
    float selected_lobe_weight;
    float total_weight;
    const int selected_lobe_index = openpbr_select_lobe(lobe, rand_x, selected_lobe_weight, total_weight);

    if (selected_lobe_index == OpenPBR_InvalidLobeIndex)
    {
        openpbr_clear_lobe_sampling_output(light_direction, weight, pdf, sampled_type);
        return false;
    }

    const vec3 remapped_rand = vec3(rand_x, rand.y, rand.z);

    // A lobe that is not there weighs nothing and is not picked; were it, there is no sample.
    bool valid_sample = false;
    if (selected_lobe_index == OpenPBR_SpecularLobeIndex)
        valid_sample =
            openpbr_sample_lobe(lobe.specular_lobe, remapped_rand, view_direction, light_direction, weight, pdf, sampled_type);
    else if (selected_lobe_index == OpenPBR_DielectricMMSLobeIndex && UCR_FAST_DIELECTRIC_MMS(lobe))
        valid_sample = openpbr_sample_lobe(lobe.dielectric_mms_lobe.lobe, remapped_rand, view_direction, light_direction,
                                           weight, pdf, sampled_type);
    else if (selected_lobe_index == OpenPBR_MetalMMSLobeIndex && UCR_FAST_METAL_MMS(lobe))
        valid_sample = openpbr_sample_lobe(lobe.metal_mms_lobe.lobe, remapped_rand, view_direction, light_direction, weight,
                                           pdf, sampled_type);
    else if (selected_lobe_index == OpenPBR_DiffuseLobeIndex && lobe.diffuse_lobe.present)
        valid_sample = openpbr_sample_lobe(lobe.diffuse_lobe.lobe, remapped_rand, view_direction, light_direction, weight,
                                           pdf, sampled_type);
    else if (selected_lobe_index == OpenPBR_ThinWallSpecularTransLobeIndex && UCR_FAST_THIN_WALL(lobe.thin_wall_specular_trans_lobe))
        valid_sample = openpbr_sample_lobe(lobe.thin_wall_specular_trans_lobe.lobe, remapped_rand, view_direction,
                                           light_direction, weight, pdf, sampled_type);
    else if (selected_lobe_index == OpenPBR_ThinWallDiffuseTransLobeIndex && UCR_FAST_THIN_WALL(lobe.thin_wall_diffuse_trans_lobe))
        valid_sample = openpbr_sample_lobe(lobe.thin_wall_diffuse_trans_lobe.lobe, remapped_rand, view_direction,
                                           light_direction, weight, pdf, sampled_type);

    if (!valid_sample)
    {
        openpbr_clear_lobe_sampling_output(light_direction, weight, pdf, sampled_type);
        return false;
    }

    // Compute overall weight and pdf with all matched lobes.
    if (!bool(sampled_type & OpenPBR_BsdfLobeTypeSpecular))
    {
        OpenPBR_DiffuseSpecular bsdf_cos = openpbr_scale_diffuse_specular(weight, pdf);
        pdf *= selected_lobe_weight;
        ucr_fast_add_lobes(lobe, view_direction, light_direction, selected_lobe_index, true, true, bsdf_cos, pdf);

        pdf /= total_weight;                                            // PDF takes all lobes into account.
        weight = openpbr_scale_diffuse_specular(bsdf_cos, 1.0f / pdf);  // Weight takes all lobes into account.
    }
    else
    {
        // A delta lobe's weight is not combined with the other lobes'.
        weight = openpbr_scale_diffuse_specular(weight, total_weight / selected_lobe_weight);
    }

    return true;
}

#undef UCR_FAST_DIELECTRIC_MMS
#undef UCR_FAST_THIN_WALL
#undef UCR_FAST_METAL_MMS

// How the fast BSDF (kernel/closure/bsdf.h) samples: a lobe is picked and gives a direction, and the
// value and the density of all lobes towards it are worked out after, once, by the code that does so
// for a light. The reference works them out behind each lobe it may pick, beside what that lobe knows of
// its own sample already. That is less arithmetic for a hit and several times the code: a coat's on a
// GPU took 880 bytes of stack a thread, which it then carries from ray to ray, where this takes 28.
//
// The directions are the reference's, by its own functions and in its order of the random numbers.
// The density and the value are the reference's too, of that direction (openpbr_pdf, openpbr_eval),
// where its sample has them of the microfacet it drew: the same but for rounding, which is a hundredth
// of the density where a lobe is as narrow as a mirror's. Their quotient, the weight, does not feel it.
// But a surface seen from its very edge can round to one that the pdf has not got the lobe of, and the
// value has (UCR_FAST_MOST_WEIGHT). tests/bsdf_test.cpp holds all of that. When the reference's sampling
// changes upstream, this follows.
//
// Included by kernel/closure/bsdf_kind.h inside the namespace of a kind of material.

// More than a sample weighs: 7.5 is the most of a quarter of a million, of random materials. Where the value
// is more than this many times the density, the reference's pdf took a microfacet a hundredth of a degree
// from the edge for one that faces away, which its value does not ask, and is that of the other lobes: up
// to 1e11 times too little. The sample then weighs 1, about what any surface reflects there.
// All of it by what the path has of each colour: behind dispersive glass that is one alone, a direction is
// drawn for that one, and may well weigh a million for the others, of which there is nothing.
#define UCR_FAST_MOST_WEIGHT 100.0f

// The part of the samples that the fuzz takes. Where the layers below have nothing to sample by, the
// reference gives it half of them, there or not, and by it finds what light such a surface still scatters.
ucr_device_fn float ucr_fast_sheen_share(ucr_private const OpenPBR_PreparedBsdf& bsdf)
{
    if (UCR_OPENPBR_FEATURE_Fuzz)
        return openpbr_sheen_probability(bsdf.fuzz_lobe, bsdf.view_direction);
    if (UCR_OPENPBR_FEATURE_EnableSheenAndCoat)
        return openpbr_estimate_lobe_contribution(bsdf.fuzz_lobe.coating_lobe, bsdf.view_direction, vec3(1.0f)) != 0.0f
                   ? 0.0f
                   : 0.5f;
    return 0.0f;
}

// The BSDF times the cosine towards wi, and the density of ucr_fast_direction there where it is asked for.
ucr_device_fn void ucr_fast_value_and_pdf(ucr_private const OpenPBR_PreparedBsdf& bsdf, const vec3 wi,
                                          const float sheenShare, const bool withPdf,
                                          ucr_private OpenPBR_DiffuseSpecular& value, ucr_private float& pdf)
{
    ucr_private const OpenPBR_CoatingLobe_AggregateLobe& coat = bsdf.fuzz_lobe.coating_lobe;
    const vec3 wo = bsdf.view_direction;
    ucr_fast_value_and_pdf(coat.base_lobe, wo, wi, true, withPdf, value, pdf);
    if (UCR_OPENPBR_FEATURE_EnableSheenAndCoat)
    {
        if (coat.inside)
            value = openpbr_scale_diffuse_specular(
                value, openpbr_coat_passage_color_multiplier(coat, -dot(wi, coat.normal_ff)));
        else
        {
            value = openpbr_combine_coat_and_base_evals(
                coat, openpbr_calculate_lobe_value(coat.coat_reflection_lobe, wo, wi), value, wi);
            if (withPdf)
                pdf = openpbr_combine_coat_and_base_pdfs(openpbr_calculate_lobe_pdf(coat.coat_reflection_lobe, wo, wi),
                                                         pdf, openpbr_coat_reflection_probability(coat, wo));
        }
        if (UCR_OPENPBR_FEATURE_Fuzz || (withPdf && sheenShare > 0.0f))
        {
            const vec3 wiLocal = openpbr_world_to_local(bsdf.fuzz_lobe.basis, wi);
            if (UCR_OPENPBR_FEATURE_Fuzz)
                value = openpbr_add_diffuse_specular(
                    openpbr_scale_diffuse_specular(value, openpbr_base_layer_scale_complete(bsdf.fuzz_lobe, wiLocal)),
                    openpbr_make_diffuse_specular_from_specular(
                        openpbr_disney_sheen_f(bsdf.fuzz_lobe, bsdf.fuzz_lobe.view_dir_local, wiLocal)));
            if (withPdf)
                pdf = mix(pdf, openpbr_disney_sheen_pdf(bsdf.fuzz_lobe, bsdf.fuzz_lobe.view_dir_local, wiLocal),
                          sheenShare);
        }
    }
}

// A direction by one of the lobes, for the random numbers u; false: none.
ucr_device_fn bool ucr_fast_direction(ucr_private const OpenPBR_PreparedBsdf& bsdf, const vec3 u,
                                      const float sheenShare, ucr_private vec3& wi,
                                      ucr_private OpenPBR_BsdfLobeType& type)
{
    ucr_private const OpenPBR_CoatingLobe_AggregateLobe& coat = bsdf.fuzz_lobe.coating_lobe;
    ucr_private const OpenPBR_AggregateLobe& base = coat.base_lobe;
    const vec3 wo = bsdf.view_direction;
    float x = u.x;
    type = OpenPBR_BsdfLobeTypeGlossy | OpenPBR_BsdfLobeTypeReflection;

    // The layer: each takes its share of u.x and leaves the rest of it to the ones below.
    if (UCR_OPENPBR_FEATURE_EnableSheenAndCoat && sheenShare > 0.0f)
    {
        if (x < sheenShare)
        {
            vec3 local;
            if (!openpbr_disney_sheen_sample_f(bsdf.fuzz_lobe, vec2(u.y, u.z), bsdf.fuzz_lobe.view_dir_local, local))
                return false;
            wi = openpbr_local_to_world(bsdf.fuzz_lobe.basis, local);
            return true;
        }
        x = (x - sheenShare) * (1.0f / (1.0f - sheenShare));
        openpbr_clamp_remapped_random_number(x);
    }
    bool ofCoat = false;
    if (UCR_OPENPBR_FEATURE_EnableSheenAndCoat && !coat.inside)
    {
        const float share = openpbr_coat_reflection_probability(coat, wo);
        ofCoat = x < share;
        x = ofCoat ? x * (1.0f / share) : (x - share) * (1.0f / (1.0f - share));
        openpbr_clamp_remapped_random_number(x);
    }
    int lobe = OpenPBR_SpecularLobeIndex;
    if (!ofCoat)
    {
        float weight, total;
        lobe = openpbr_select_lobe(base, x, weight, total);
        if (!ucr_fast_has_lobe(base, lobe))
            return false;
    }

    // Light through a thin wall leaves as if the wall reflected it, on the other side.
    const bool throughWall = UCR_OPENPBR_FEATURE_ThinWalled && (lobe == OpenPBR_ThinWallSpecularTransLobeIndex ||
                                                                lobe == OpenPBR_ThinWallDiffuseTransLobeIndex);
    if (throughWall)
        type = OpenPBR_BsdfLobeTypeGlossy | OpenPBR_BsdfLobeTypeTransmission;

    // The lobes of microfacets: one is drawn, and reflects or refracts.
    if (lobe == OpenPBR_SpecularLobeIndex || (throughWall && lobe == OpenPBR_ThinWallSpecularTransLobeIndex))
    {
        vec3 n = base.specular_lobe.normal_ff, from = wo;
        OpenPBR_AnisotropicGGXSmithVNDFMicrofacetDistribution microfacets = base.specular_lobe.microfacet_distr;
        if (ofCoat)
        {
            n = coat.coat_reflection_lobe.normal_ff;
            microfacets = coat.coat_reflection_lobe.microfacet_distr;
        }
        else if (throughWall)
        {
            n = base.thin_wall_specular_trans_lobe.lobe.flipped_lobe.normal_ff;
            microfacets = base.thin_wall_specular_trans_lobe.lobe.flipped_lobe.microfacet_distr;
            from = reflect(wo, n);
        }
        const vec3 h = openpbr_sample_ggx_smith_vndf(microfacets, from, n, vec2(x, u.y));
        const float cosine = dot(from, h);
        if (cosine < 0.0f)
            return false;
        if (UCR_OPENPBR_FEATURE_EnableTranslucency && !ofCoat && !throughWall)
        {
            const OpenPBR_AllCoefficientsAndProbabilities sides = openpbr_all_coefficients_and_probabilities(
                base.specular_lobe.refl_trans_coeff, base.specular_lobe.path_throughput, cosine);
            const float reflected = sides.reflection_probability, refracted = sides.transmission_probability;
            if (reflected + refracted == 0.0f)
                return false;
            if (!(u.z < reflected))
            {
                type = OpenPBR_BsdfLobeTypeGlossy | OpenPBR_BsdfLobeTypeTransmission;
                float eta = base.specular_lobe.eta_t_over_eta_i.x;
                if (UCR_OPENPBR_FEATURE_EnableDispersion)
                {
                    // One wavelength's refraction, by what each has of the path's light.
                    const float pick = (u.z - reflected) / refracted;
                    const vec3 share = openpbr_channel_probabilities(base.specular_lobe);
                    if (!(pick < share.x))
                        eta = pick < share.x + share.y ? base.specular_lobe.eta_t_over_eta_i.y
                                                       : base.specular_lobe.eta_t_over_eta_i.z;
                }
                return openpbr_refract(wo, h, cosine, eta, wi) && dot(wo, n) * dot(wi, n) < 0.0f;
            }
        }
        wi = openpbr_fast_normalize(-from + h * 2.0f * cosine);
        return dot(from, n) * dot(n, wi) > 0.0f;
    }

    // The others, which are smooth over the hemisphere: by the cosine, or all of it alike for the light
    // that microfacets scatter more than once, which for a dielectric leaves on both sides.
    vec3 n, local;
    if (lobe == OpenPBR_DiffuseLobeIndex || throughWall)
    {
        n = throughWall ? base.thin_wall_diffuse_trans_lobe.lobe.flipped_lobe.normal_ff
                        : base.diffuse_lobe.lobe.normal_ff;
        type = OpenPBR_BsdfLobeTypeDiffuse |
               (throughWall ? OpenPBR_BsdfLobeTypeTransmission : OpenPBR_BsdfLobeTypeReflection);
        local = openpbr_sample_unit_hemisphere_cosine(vec2(x, u.y));
        if (local.z == 0.0f)
            return false;
    }
    else
    {
        float side = 1.0f;
        if (UCR_OPENPBR_FEATURE_EnableTranslucency && lobe == OpenPBR_DielectricMMSLobeIndex)
        {
            n = base.dielectric_mms_lobe.lobe.normal_ff;
            const float reflected = base.dielectric_mms_lobe.lobe.reflection_ratio_ti;
            side = x < reflected ? 1.0f : -1.0f;
            x = x < reflected ? x / reflected : (x - reflected) / (1.0f - reflected);
            openpbr_clamp_remapped_random_number(x);
            if (side < 0.0f)
                type = OpenPBR_BsdfLobeTypeGlossy | OpenPBR_BsdfLobeTypeTransmission;
        }
        else
            n = base.metal_mms_lobe.lobe.normal_ff;
        const float across = sqrt(1.0f - openpbr_square(x));
        const float azimuth = OpenPBR_TwoPi * u.y;
        local = vec3(cos(azimuth) * across, sin(azimuth) * across, side * x);
    }
    wi = openpbr_local_to_world(openpbr_make_basis(n), local);
    return true;
}

// What a path asks towards one direction, the light's or its own (UcrClosureQuery).
ucr_device_fn void ucr_fast_towards(ucr_private const OpenPBR_PreparedBsdf& bsdf,
                                    ucr_private const UcrClosureQuery& query, const float sheenShare, const bool light,
                                    const vec3 wi, const OpenPBR_BsdfLobeType type, ucr_private UcrClosureResult& result)
{
    OpenPBR_DiffuseSpecular value;
    float pdf;
    ucr_fast_value_and_pdf(bsdf, wi, sheenShare, !light || (query.wanted & UCR_CLOSURE_LIGHT_PDF) != 0u, value, pdf);
    if (light)
    {
        value.diffuse *= query.lightDiffuse;
        value.specular *= query.lightSpecular;
        result.light = value;
        result.lightPdf = ucr_luminance(openpbr_get_sum_of_diffuse_specular(value)) > 0.0f ? pdf : 0.0f;
    }
    else if ((query.wanted & UCR_CLOSURE_SAMPLE) == 0u)
    {
        result.wi = wi;
        result.pdf = pdf;
        result.scattered = value;
    }
    else
    {
        const float most = openpbr_max3(openpbr_get_sum_of_diffuse_specular(value) * query.throughput) /
                           max(openpbr_max3(query.throughput), OpenPBR_FloatMin);
        if (most > UCR_FAST_MOST_WEIGHT * pdf)
            pdf = most;
        if (pdf > OpenPBR_FloatMin)
        {
            result.wi = wi;
            result.lobe = type;
            result.pdf = pdf;
            result.scattered = openpbr_scale_diffuse_specular(value, 1.0f / pdf);
        }
    }
}

// All that a path asks of the prepared layers.
ucr_device_fn void ucr_fast_answer(ucr_private const OpenPBR_PreparedBsdf& bsdf,
                                   ucr_private const UcrClosureQuery& query, ucr_private UcrClosureResult& result)
{
    const float sheenShare = ucr_fast_sheen_share(bsdf);
    const bool light = (query.wanted & UCR_CLOSURE_LIGHT) != 0u;
    vec3 wi = query.u;
    OpenPBR_BsdfLobeType type = OpenPBR_BsdfLobeTypeNone;
    bool onward = (query.wanted & UCR_CLOSURE_TOWARDS_U) != 0u;
    if ((query.wanted & UCR_CLOSURE_SAMPLE) != 0u)
        onward = ucr_fast_direction(bsdf, query.u, sheenShare, wi, type);
#if UCR_CLOSURE_IN_TURN
    // One copy of the code for both: worth more than the turn costs where it is large and inlined.
    for (int turn = light ? 0 : 1; turn < (onward ? 2 : 1); ++turn)
        ucr_fast_towards(bsdf, query, sheenShare, turn == 0, turn == 0 ? query.toLight : wi, type, result);
#else
    if (light)
        ucr_fast_towards(bsdf, query, sheenShare, true, query.toLight, type, result);
    if (onward)
        ucr_fast_towards(bsdf, query, sheenShare, false, wi, type, result);
#endif
}

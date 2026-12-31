// A surface hit's closure in one call: prepared, evaluated towards the light and sampled.
//
// Included by kernel/closure/bsdf.h in each namespace that holds an OpenPBR (the reference's, and
// the fast one's for each kind of material), so without a guard: the names are the namespace's own,
// and so are the parts of OpenPBR it has (UCR_OPENPBR_FEATURE_*).

// OpenPBR's inputs from a material's slots. An input of a part the namespace does not have is zero
// for every hit that gets here, and written as the constant it is: the compiler then leaves out what
// OpenPBR has no switch for, like the interference of a thin film in every evaluation.
ucr_device_fn OpenPBR_ResolvedInputs ucr_resolve_openpbr(ucr_private const float* s)
{
    OpenPBR_ResolvedInputs in = openpbr_make_default_resolved_inputs();
    in.base_weight = s[UCR_SLOT_BASE_WEIGHT];
    in.base_color = ucr_slot3(s, UCR_SLOT_BASE_COLOR);
    in.base_diffuse_roughness = s[UCR_SLOT_BASE_DIFFUSE_ROUGHNESS];
    in.base_metalness = UCR_OPENPBR_FEATURE_EnableMetallic ? s[UCR_SLOT_BASE_METALNESS] : 0.0f;
    in.subsurface_weight = UCR_OPENPBR_FEATURE_EnableTranslucency ? s[UCR_SLOT_SUBSURFACE_WEIGHT] : 0.0f;
    in.subsurface_color = ucr_slot3(s, UCR_SLOT_SUBSURFACE_COLOR);
    in.subsurface_radius = s[UCR_SLOT_SUBSURFACE_RADIUS];
    in.subsurface_radius_scale = ucr_slot3(s, UCR_SLOT_SUBSURFACE_RADIUS_SCALE);
    in.subsurface_scatter_anisotropy = s[UCR_SLOT_SUBSURFACE_SCATTER_ANISOTROPY];
    in.specular_weight = s[UCR_SLOT_SPECULAR_WEIGHT];
    in.specular_color = ucr_slot3(s, UCR_SLOT_SPECULAR_COLOR);
    in.specular_roughness = s[UCR_SLOT_SPECULAR_ROUGHNESS];
    in.specular_roughness_anisotropy = s[UCR_SLOT_SPECULAR_ROUGHNESS_ANISOTROPY];
    in.specular_ior = s[UCR_SLOT_SPECULAR_IOR];
    in.coat_weight = UCR_OPENPBR_FEATURE_Coat ? s[UCR_SLOT_COAT_WEIGHT] : 0.0f;
    in.coat_color = ucr_slot3(s, UCR_SLOT_COAT_COLOR);
    in.coat_roughness = s[UCR_SLOT_COAT_ROUGHNESS];
    in.coat_roughness_anisotropy = s[UCR_SLOT_COAT_ROUGHNESS_ANISOTROPY];
    in.coat_ior = s[UCR_SLOT_COAT_IOR];
    in.coat_darkening = s[UCR_SLOT_COAT_DARKENING];
    in.fuzz_weight = UCR_OPENPBR_FEATURE_Fuzz ? s[UCR_SLOT_FUZZ_WEIGHT] : 0.0f;
    in.fuzz_color = ucr_slot3(s, UCR_SLOT_FUZZ_COLOR);
    in.fuzz_roughness = s[UCR_SLOT_FUZZ_ROUGHNESS];
    in.transmission_weight = UCR_OPENPBR_FEATURE_EnableTranslucency ? s[UCR_SLOT_TRANSMISSION_WEIGHT] : 0.0f;
    in.transmission_color = ucr_slot3(s, UCR_SLOT_TRANSMISSION_COLOR);
    in.transmission_depth = s[UCR_SLOT_TRANSMISSION_DEPTH];
    in.transmission_scatter = ucr_slot3(s, UCR_SLOT_TRANSMISSION_SCATTER);
    in.transmission_scatter_anisotropy = s[UCR_SLOT_TRANSMISSION_SCATTER_ANISOTROPY];
    in.transmission_dispersion_scale =
        UCR_OPENPBR_FEATURE_EnableDispersion ? s[UCR_SLOT_TRANSMISSION_DISPERSION_SCALE] : 0.0f;
    in.transmission_dispersion_abbe_number = s[UCR_SLOT_TRANSMISSION_DISPERSION_ABBE_NUMBER];
    in.thin_film_weight = UCR_OPENPBR_FEATURE_ThinFilm ? s[UCR_SLOT_THIN_FILM_WEIGHT] : 0.0f;
    in.thin_film_thickness = UCR_OPENPBR_FEATURE_ThinFilm ? s[UCR_SLOT_THIN_FILM_THICKNESS] : 0.0f;
    in.thin_film_ior = s[UCR_SLOT_THIN_FILM_IOR];
    in.emission_luminance = s[UCR_SLOT_EMISSION_LUMINANCE];
    in.emission_color = ucr_slot3(s, UCR_SLOT_EMISSION_COLOR);
    in.geometry_opacity = s[UCR_SLOT_GEOMETRY_OPACITY];
    in.geometry_thin_walled = UCR_OPENPBR_FEATURE_ThinWalled && s[UCR_SLOT_GEOMETRY_THIN_WALLED] != 0.0f;
    return in;
}

// The prepared layers' value, pdf and sample. Without fuzz they are the coat's, which the reference
// leaves in the fuzz: a layer that is not there passes everything through. But where the layers below
// have nothing to sample by, the reference takes the fuzz for half of the samples, there or not, and by
// it finds what light such a surface still scatters: that is left to it.
ucr_device_fn bool ucr_closure_coat_on_top(ucr_private const OpenPBR_PreparedBsdf& bsdf)
{
    return UCR_OPENPBR_FEATURE_EnableSheenAndCoat && !UCR_OPENPBR_FEATURE_Fuzz &&
           openpbr_estimate_lobe_contribution(bsdf.fuzz_lobe.coating_lobe, bsdf.view_direction,
                                              ucr_make_float3(1.0f, 1.0f, 1.0f)) != 0.0f;
}

ucr_device_fn OpenPBR_DiffuseSpecular ucr_closure_value(ucr_private const OpenPBR_PreparedBsdf& bsdf, ucr_float3 wi)
{
#if defined(UCR_TARGET_METAL) && !defined(UCR_CLOSURE_FAST)
    return ucr_openpbr_eval(bsdf, wi);
#else
    if (UCR_OPENPBR_FEATURE_EnableSheenAndCoat && !UCR_OPENPBR_FEATURE_Fuzz)
        return openpbr_calculate_lobe_value(bsdf.fuzz_lobe.coating_lobe, bsdf.view_direction, wi);
    return openpbr_eval(bsdf, wi);
#endif
}

ucr_device_fn float ucr_closure_pdf(ucr_private const OpenPBR_PreparedBsdf& bsdf, ucr_float3 wi)
{
#if defined(UCR_TARGET_METAL) && !defined(UCR_CLOSURE_FAST)
    return ucr_openpbr_pdf(bsdf, wi);
#else
    if (ucr_closure_coat_on_top(bsdf))
        return openpbr_calculate_lobe_pdf(bsdf.fuzz_lobe.coating_lobe, bsdf.view_direction, wi);
    return openpbr_pdf(bsdf, wi);
#endif
}

ucr_device_fn void ucr_closure_sample(ucr_private const OpenPBR_PreparedBsdf& bsdf, ucr_float3 u,
                                      ucr_private ucr_float3& wi, ucr_private OpenPBR_DiffuseSpecular& weight,
                                      ucr_private float& pdf, ucr_private OpenPBR_BsdfLobeType& lobe)
{
#if defined(UCR_TARGET_METAL) && !defined(UCR_CLOSURE_FAST)
    ucr_openpbr_sample(bsdf, u, wi, weight, pdf, lobe);
#else
    if (ucr_closure_coat_on_top(bsdf))
    {
        if (!openpbr_sample_lobe(bsdf.fuzz_lobe.coating_lobe, u, bsdf.view_direction, wi, weight, pdf, lobe))
            pdf = 0.0f;
        return;
    }
    openpbr_sample(bsdf, u, wi, weight, pdf, lobe);
#endif
}

UCR_CLOSURE_FN void ucr_closure(ucr_private const float* slots, UcrClosureQuery query,
                                ucr_private UcrClosureResult& result)
{
    OpenPBR_ResolvedInputs inputs = ucr_resolve_openpbr(slots);
    inputs.geometry_basis = openpbr_make_basis(query.n, query.t, query.handed);
    inputs.geometry_coat_basis = openpbr_make_basis(query.coatN, query.coatT, query.handed);
    inputs.specular_roughness = max(inputs.specular_roughness, query.minRoughness);
    inputs.coat_roughness = max(inputs.coat_roughness, query.minRoughness);

    // A constant where no scene has one thing inside another: OpenPBR's arithmetic with it is then left out.
    const float exteriorIor = ucr_feature_nested ? query.exteriorIor : OpenPBR_VacuumIor;
    OpenPBR_PreparedBsdf bsdf = openpbr_prepare(inputs, query.throughput, query.rgbWavelengths, exteriorIor, query.wo);
#if defined(UCR_TARGET_METAL)
    if (ucr_ablated(UCR_TWICE_PREPARE) && query.benchRuns)
    {
        // Benchmarks only (kernel/util/bench.h). Either result may be the one used, as far as the
        // compiler knows, so it has to work both out in full.
        const float one = query.benchOne;
        float slotsAgain[UCR_SLOT_STORAGE];
        for (uint32_t i = 0; i < UCR_SLOT_STORAGE; ++i)
            slotsAgain[i] = slots[i] * one;
        OpenPBR_ResolvedInputs inputsAgain = ucr_resolve_openpbr(slotsAgain);
        inputsAgain.specular_roughness = inputs.specular_roughness * one;
        inputsAgain.coat_roughness = inputs.coat_roughness * one;
        inputsAgain.geometry_basis = inputs.geometry_basis;
        inputsAgain.geometry_coat_basis = inputs.geometry_coat_basis;
        const OpenPBR_PreparedBsdf again =
            openpbr_prepare(inputsAgain, query.throughput * one, query.rgbWavelengths, exteriorIor, query.wo * one);
        if (query.benchAlways)
            bsdf = again;
    }
#endif
    result.emission = bsdf.emission;
    result.volume = bsdf.volume;
    // Set whether asked for or not: what is left undefined on one way through costs a GPU's compiler
    // registers on every way (chess_plain of tools/bench: a third of its time).
    result.light = result.scattered = openpbr_make_zero_diffuse_specular();
    result.lightPdf = result.pdf = 0.0f;
    result.wi = query.wo;
    result.lobe = OpenPBR_BsdfLobeTypeNone;
#ifdef UCR_CLOSURE_FAST
    ucr_fast_answer(bsdf, query, result);
#else
    if ((query.wanted & UCR_CLOSURE_LIGHT) != 0u)
    {
        OpenPBR_DiffuseSpecular value = ucr_closure_value(bsdf, query.toLight);
#if defined(UCR_TARGET_METAL)
        if (ucr_ablated(UCR_TWICE_EVAL) && query.benchRuns)
        {
            const OpenPBR_DiffuseSpecular again = ucr_closure_value(bsdf, query.toLight * query.benchOne);
            value.diffuse = (value.diffuse + again.diffuse) * 0.5f;
            value.specular = (value.specular + again.specular) * 0.5f;
        }
#endif
        value.diffuse *= query.lightDiffuse;
        value.specular *= query.lightSpecular;
        result.light = value;
        if ((query.wanted & UCR_CLOSURE_LIGHT_PDF) != 0u &&
            ucr_luminance(openpbr_get_sum_of_diffuse_specular(value)) > 0.0f)
        {
            result.lightPdf = ucr_closure_pdf(bsdf, query.toLight);
#if defined(UCR_TARGET_METAL)
            if (ucr_ablated(UCR_TWICE_PDF) && query.benchRuns)
                result.lightPdf = (result.lightPdf + ucr_closure_pdf(bsdf, query.toLight * query.benchOne)) * 0.5f;
#endif
        }
    }
    if ((query.wanted & UCR_CLOSURE_SAMPLE) != 0u)
    {
        ucr_closure_sample(bsdf, query.u, result.wi, result.scattered, result.pdf, result.lobe);
#if defined(UCR_TARGET_METAL)
        if (ucr_ablated(UCR_TWICE_SAMPLE) && query.benchRuns)
        {
            ucr_float3 wi = result.wi;
            float pdf = 0.0f;
            OpenPBR_BsdfLobeType lobe = OpenPBR_BsdfLobeTypeNone;
            OpenPBR_DiffuseSpecular again = openpbr_make_zero_diffuse_specular();
            ucr_closure_sample(bsdf, query.u * query.benchOne, wi, again, pdf, lobe);
            result.wi = (result.wi + wi) * 0.5f;
            result.pdf = (result.pdf + pdf) * 0.5f;
            result.scattered.diffuse = (result.scattered.diffuse + again.diffuse) * 0.5f;
            result.scattered.specular = (result.scattered.specular + again.specular) * 0.5f;
            result.lobe = result.lobe | lobe;
        }
#endif
    }
    else if ((query.wanted & UCR_CLOSURE_TOWARDS_U) != 0u)
    {
        result.wi = query.u;
        result.pdf = ucr_closure_pdf(bsdf, query.u);
        result.scattered = ucr_closure_value(bsdf, query.u);
    }
#endif
}

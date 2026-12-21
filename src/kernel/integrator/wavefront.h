// The wavefront driver's stages (docs/ARCHITECTURE.md §7.1): the bounce of ucr_path_trace cut where
// it traces rays, so that each part runs as a kernel of its own over a queue of paths:
//
//   generate ─► intersect ─► [sort by material] ─► shade ─► shadow ─┐
//                   ▲                                │               │
//                   └──────────── paths that go on ──┘     film ◄────┘ (once no path is left)
//
// The BSDF is in the shade stage alone and the ray queries are in intersect and shadow, so neither
// has to keep the other's registers. What a path carries from one stage to the next is a
// UcrWavefrontPath in device memory; its random numbers are made again from pixel, sample and
// bounce, with the same domains as the megakernel's, so both drivers draw the same numbers.
//
// The stages do what ucr_path_trace does for the base features. A frame that needs path guiding,
// the radiance cache, light sample reuse, AOVs besides colour, depth and ids, interactive guides,
// volumes, a lens or a debug view is left to the megakernel (the Metal backend decides).
#pragma once

#include "kernel/film/film.h"
#include "kernel/integrator/path_trace.h"
#include "kernel/integrator/wavefront_types.h"

// What a shade stage did with its path.
#define UCR_WF_END 0u       // the path is finished
#define UCR_WF_CONTINUE 1u  // it traces another ray

ucr_device_fn ucr_float3 ucr_wf_load3(ucr_private const float* a)
{
    return ucr_make_float3(a[0], a[1], a[2]);
}

ucr_device_fn void ucr_wf_store3(ucr_private float* a, ucr_float3 v)
{
    a[0] = v.x;
    a[1] = v.y;
    a[2] = v.z;
}

// The sampler of a path's sample at a bounce, as ucr_path_trace has it there.
ucr_device_fn UcrRng ucr_wf_rng(ucr_constant UcrFrameParams& params, UcrSceneView scene, uint32_t pixel,
                                uint32_t sample, uint32_t bounce)
{
    const uint32_t x = pixel % params.width, y = pixel / params.width;
    UcrRng rng = ucr_rng_init(x + params.pixelOffsetX, y + params.pixelOffsetY, sample, params.seed, scene.blueNoise);
    if (bounce >= 2u)
        ucr_rng_drop_blue_noise(rng);
    return rng;
}

// When in the shutter a path is (ucr_film_pixel): the frame's own moment for the first sample.
ucr_device_fn float ucr_wf_time(ucr_constant UcrFrameParams& params, UcrSceneView scene, uint32_t pixel,
                                uint32_t sample, bool first)
{
    if (!(ucr_feature_motion || params.cameraKeys > 1u) || first)
        return params.frameTime;
    return ucr_rng_time(ucr_wf_rng(params, scene, pixel, sample, 0u));
}

// The camera ray of a pixel's sample and its differentials, as ucr_film_pixel makes them.
ucr_device_fn void ucr_wf_camera(ucr_constant UcrFrameParams& params, UcrSceneView scene, uint32_t pixel,
                                 uint32_t sample, bool first, ucr_private ucr_float3& origin,
                                 ucr_private ucr_float3& direction, ucr_private UcrRayDiff& rayDiff)
{
    const uint32_t x = pixel % params.width, y = pixel / params.width;
    UcrRng rng = ucr_wf_rng(params, scene, pixel, sample, 0u);
    float jx, jy;
    ucr_rng_next2(rng, jx, jy);
    if (first)
        jx = jy = 0.5f;
    const float time = ucr_wf_time(params, scene, pixel, sample, first);
    float lx = 0.0f, ly = 0.0f;
    if (ucr_has_lens(params) && !first)
    {
        float u, v;
        ucr_rng_lens(rng, u, v);
        ucr_lens_point(u, v, lx, ly);
    }
    ucr_camera_ray(params, float(x) + jx, float(y) + jy, time, lx, ly, origin, direction);
    rayDiff = ucr_camera_ray_diff(params, float(x) + jx, float(y) + jy, time, lx, ly, origin, direction);
}

// Generate: a pixel's camera path for a sample.
ucr_device_fn UcrWavefrontPath ucr_wf_generate(ucr_constant UcrFrameParams& params, UcrSceneView scene,
                                               uint32_t pixel, uint32_t sample)
{
    const bool first = sample == 0u;
    ucr_float3 origin, direction;
    UcrRayDiff rayDiff;
    ucr_wf_camera(params, scene, pixel, sample, first, origin, direction, rayDiff);

    UcrWavefrontPath path;
    ucr_wf_store3(path.origin, origin);
    ucr_wf_store3(path.direction, direction);
    ucr_wf_store3(path.throughput, ucr_make_float3(1.0f, 1.0f, 1.0f));
    ucr_wf_store3(path.radiance, ucr_make_float3(0.0f, 0.0f, 0.0f));
    ucr_wf_store3(path.scatterPoint, origin);
    ucr_wf_store3(path.scatterNormal, ucr_make_float3(0.0f, 0.0f, 1.0f));
    path.segmentStart = 0.0f;
    path.scatterPdf = 0.0f;
    path.minRoughness = 0.0f;
    path.coneWidth = 0.5f * (length(rayDiff.dOdx) + length(rayDiff.dOdy));
    path.coneSpread = 0.5f * (length(rayDiff.dDdx) + length(rayDiff.dDdy));
    path.alpha = 0.0f;
    path.sample = sample;
    path.bounce = 0u;
    path.passThrough = 0u;
    path.flags = UCR_WF_PRIMARY | (first ? UCR_WF_FIRST : 0u);
    path.scatterMask = UCR_LINK_ALL;
    return path;
}

// The medium of a path that has none of its own yet.
ucr_device_fn UcrWavefrontMedium ucr_wf_no_medium()
{
    UcrWavefrontMedium medium;
    ucr_wf_store3(medium.wavelengths, OpenPBR_BaseRgbWavelengths_nm);
    const OpenPBR_HomogeneousVolume none = openpbr_make_empty_volume();
    ucr_wf_store3(medium.volumeExtinction, none.extinction_coefficient);
    ucr_wf_store3(medium.volumeAlbedo, none.albedo);
    medium.volumeAnisotropy = none.anisotropy;
    return medium;
}

// Intersect: the sort key of what a ray hit.
ucr_device_fn uint32_t ucr_wf_sort_key(UcrSceneView scene, UcrHit hit, uint32_t buckets)
{
    return hit.hit ? min(scene.instances[hit.instance].material, buckets - 2u) : buckets - 1u;
}

ucr_device_fn UcrWavefrontHit ucr_wf_pack_hit(UcrHit hit, uint32_t key)
{
    UcrWavefrontHit h;
    h.t = hit.t;
    h.u = hit.u;
    h.v = hit.v;
    h.instance = hit.hit ? hit.instance : UCR_WF_MISS;
    h.primitive = hit.primitive;
    h.key = key;
    return h;
}

ucr_device_fn UcrHit ucr_wf_unpack_hit(UcrWavefrontHit h)
{
    UcrHit hit;
    hit.hit = h.instance != UCR_WF_MISS;
    hit.t = h.t;
    hit.u = h.u;
    hit.v = h.v;
    hit.instance = h.instance;
    hit.primitive = h.primitive;
    return hit;
}

// Shade: one bounce of ucr_path_trace from the hit on, without the ray queries. Next event
// estimation's shadow ray goes to shadow (shadowed says whether there is one); the radiance it
// brings is added by the shadow stage. The first sample writes depth and ids to the film. medium is
// the path's when it has UCR_WF_MEDIUM, else ucr_wf_no_medium(), and is kept if it has it after.
// Returns UCR_WF_CONTINUE when the path traces another ray from path's new origin.
template <typename Textures>
ucr_device_fn uint32_t ucr_wf_shade(ucr_constant UcrFrameParams& params, UcrSceneView scene,
                                    ucr_private Textures& textures, UcrFilm film, uint32_t pixel,
                                    ucr_private UcrWavefrontPath& path, ucr_private UcrWavefrontMedium& medium, UcrHit hit,
                                    ucr_private UcrWavefrontShadow& shadow, ucr_private bool& shadowed)
{
    shadowed = false;
    const bool first = (path.flags & UCR_WF_FIRST) != 0u;
    scene.time = ucr_wf_time(params, scene, pixel, path.sample, first);
    uint32_t bounce = path.bounce;
    UcrRng rng = ucr_wf_rng(params, scene, pixel, path.sample, bounce);
    UcrAovPixel aov;  // no AOVs: ucr_feature_aovs is off in the wavefront's variants
    aov.frame = nullptr;
    aov.pixel = pixel;
    UcrVolumeRng volumeRng;
    volumeRng.state = 0u;

    ucr_float3 origin = ucr_wf_load3(path.origin);
    ucr_float3 direction = ucr_wf_load3(path.direction);
    ucr_float3 throughput = ucr_wf_load3(path.throughput);
    ucr_float3 radiance = ucr_wf_load3(path.radiance);
    ucr_float3 scatterPoint = ucr_wf_load3(path.scatterPoint);
    ucr_float3 scatterNormal = ucr_wf_load3(path.scatterNormal);
    bool primary = (path.flags & UCR_WF_PRIMARY) != 0u;
    bool inVolume = (path.flags & UCR_WF_IN_VOLUME) != 0u;
    bool scatterTwoSided = (path.flags & UCR_WF_TWO_SIDED) != 0u;
    bool hasRgbWavelengths = (path.flags & UCR_WF_WAVELENGTHS) != 0u;
    ucr_float3 rgbWavelengths = ucr_wf_load3(medium.wavelengths);
    OpenPBR_HomogeneousVolume volume;
    volume.extinction_coefficient = ucr_wf_load3(medium.volumeExtinction);
    volume.albedo = ucr_wf_load3(medium.volumeAlbedo);
    volume.anisotropy = medium.volumeAnisotropy;
    float segmentStart = path.segmentStart;
    float scatterPdf = path.scatterPdf;
    float minRoughness = path.minRoughness;
    float coneWidth = path.coneWidth;
    float coneSpread = path.coneSpread;
    uint32_t passThrough = path.passThrough;
    uint32_t scatterMask = path.scatterMask;
    const UcrLightPicker picker = ucr_light_picker(params, scene);
    const uint32_t bounceBase = 16u + bounce * 16u;

    uint32_t outcome = UCR_WF_END;
    do
    {
        const float clampHere = bounce >= 2u ? params.clampIndirect : 0.0f;
        if (!primary && params.lightCount > 0u)
            radiance += ucr_lights_along_ray(params, scene, textures, scatterPoint, scatterNormal, scatterTwoSided,
                                             direction, segmentStart, hit.hit ? segmentStart + hit.t : UCR_RAY_FAR,
                                             scatterPdf, scatterMask, throughput, clampHere, !hit.hit,
                                             ucr_make_float3(1.0f, 1.0f, 1.0f), origin, volumeRng, aov);

        // Scattering inside a volume, before the next surface.
        if (ucr_feature_translucency && inVolume && openpbr_is_homogeneous_volume(volume))
        {
            const float tSurface = hit.hit ? hit.t : UCR_RAY_FAR;
            float tEvent = UCR_RAY_FAR;
            openpbr_sample_event_distance(volume, throughput, min(ucr_rng_at(rng, bounceBase + 3u), 0.99999994f), tEvent);
            if (tEvent < tSurface)
            {
                throughput *= openpbr_calculate_weight_for_event_at_distance(volume, throughput, tEvent);
                origin = origin + direction * tEvent;
                float r0, r1;
                ucr_rng_at2(rng, bounceBase + 4u, r0, r1);
                direction = openpbr_sample_anisotropic_phase_function(volume, -direction, vec2(r0, r1));
                scatterPoint = origin;
                scatterMask = UCR_LINK_ALL;
                segmentStart = 0.0f;
                scatterPdf = 0.0f;
                minRoughness = max(minRoughness, params.glossyFilter);
                coneWidth = coneWidth + coneSpread * tEvent;
                coneSpread = min(coneSpread + 0.5f, 1.0f);
                ++bounce;
                primary = false;
                outcome = UCR_WF_CONTINUE;
                break;
            }
            throughput *= openpbr_calculate_weight_for_surface_at_distance(volume, throughput, tSurface);
        }

        if (!hit.hit)
        {
            // Camera rays see the domes as they are (other rays added them above).
            if (primary && (params.flags & UCR_FRAME_DOME_VISIBLE_TO_CAMERA) != 0u)
                for (uint32_t l = 0; l < params.lightCount; ++l)
                    if (scene.lights[l].type == UCR_LIGHT_DOME)
                    {
                        float pdf;
                        radiance += throughput * ucr_dome_eval(scene.lights[l], scene.lightData, textures, direction, pdf);
                    }
            break;
        }

        const UcrSurface surface = ucr_surface_at(scene, hit, origin, direction);
        const UcrMaterialGpu material = scene.materials[surface.material];
        const bool isHair = (material.flags & UCR_MATERIAL_HAIR) != 0u;
        const float hitConeRadius = coneWidth + coneSpread * hit.t;

        // A Chiang hair BSDF already accounts for internal fiber bounces; a ray that emerges
        // inside a curved hair cylinder and grazes its back wall passes through transparently.
        if (isHair && !surface.frontFacing && surface.curveRadius > 0.0f)
        {
            if (++passThrough > UCR_MAX_PASS_THROUGH)
                break;
            origin = ucr_offset_origin(surface.position, direction);
            segmentStart += hit.t;
            coneWidth = hitConeRadius;
            outcome = UCR_WF_CONTINUE;
            break;
        }

        // The material's inputs: folded constants, then the program for what varies.
        float slots[UCR_SLOT_STORAGE];
        for (int i = 0; i < UCR_SLOT_STORAGE; ++i)
            slots[i] = material.slots[i];
        if (material.codeCount > 0u)
        {
            // Camera rays keep their differentials through cut-outs (ucr_path_trace moves their
            // origins along), others use the ray cone.
            UcrRayDiff rayDiff = ucr_make_empty_ray_diff();
            if (primary)
            {
                ucr_float3 o, d;
                ucr_wf_camera(params, scene, pixel, path.sample, first, o, d, rayDiff);
                rayDiff.dOdx += rayDiff.dDdx * segmentStart;
                rayDiff.dOdy += rayDiff.dDdy * segmentStart;
            }
            UcrShadingEnv<Textures> env;
            env.mesh = scene.meshes[surface.mesh];
            env.instance = scene.instances[surface.instance];
            if (ucr_feature_motion && env.instance.motionKeys > 1u)
                ucr_move_instance(scene, env.instance);
            env.surface = surface;
            ucr_surface_uv_diffs(scene, env.instance, env.mesh, hit.t, direction, rayDiff, hitConeRadius, env.surface);
            env.textures = &textures;
            env.timeCode = params.frame;
            ucr_material_run(scene.materialCode + material.codeOffset, material.codeCount,
                             scene.materialConstants + material.constOffset, slots, env);
        }

        // Cut-outs: the path passes through with the probability of transparency.
        if ((material.flags & UCR_MATERIAL_HAS_OPACITY) != 0u)
        {
            const float opacity = clamp(slots[UCR_SLOT_GEOMETRY_OPACITY], 0.0f, 1.0f);
            if (opacity < 1.0f && ucr_rng_at(rng, bounceBase + 6u + passThrough * 0x10000u) >= opacity)
            {
                if (++passThrough > UCR_MAX_PASS_THROUGH)
                    break;
                origin = ucr_offset_origin(surface.position, -surface.geometricNormal);
                segmentStart += hit.t;
                coneWidth = hitConeRadius;
                outcome = UCR_WF_CONTINUE;
                break;
            }
        }

        if (primary)
        {
            path.alpha = 1.0f;
            if (first)
            {
                float clipW = 1.0f;
                const ucr_float3 clip = ucr_transform_point_rows(params.worldToClip, surface.position, clipW);
                film.depth[pixel] = clamp(0.5f * clip.z + 0.5f, 0.0f, 1.0f);
                const UcrInstanceGpu inst = scene.instances[hit.instance];
                film.primId[pixel] = inst.primId;
                film.instanceId[pixel] = inst.instanceId;
                film.elementId[pixel] = scene.meshes[inst.mesh].faceIds[hit.primitive];
            }
        }

        const ucr_float3 wo = -direction;
        ucr_float3 n = ucr_slot_direction(slots, UCR_SLOT_GEOMETRY_NORMAL, surface.shadingNormal);
        if (dot(n, surface.geometricNormal) < 0.0f)
            n = -n;
        // Where the shading normal faces away from the viewer (silhouettes of coarse meshes,
        // steep normal maps) the geometric normal takes over.
        if (dot(n, wo) <= 1e-4f)
            n = surface.geometricNormal;
        const ucr_float3 t = ucr_slot_direction(slots, UCR_SLOT_GEOMETRY_TANGENT, surface.tangent);

        ucr_float3 lightContribution = ucr_make_float3(0.0f, 0.0f, 0.0f);
        ucr_float3 toLight = ucr_make_float3(0.0f, 0.0f, 1.0f);
        float lightDistance = UCR_LIGHT_INFINITE;
        const uint32_t receiverMask = scene.instances[surface.instance].linkMask;
        uint32_t shadowMask = UCR_LINK_ALL;
        uint32_t lightEnd = UCR_LPE_END_EMISSION;

        ucr_float3 wi = ucr_make_float3(0.0f, 0.0f, 1.0f);
        ucr_float3 sampleWeight = ucr_make_float3(0.0f, 0.0f, 0.0f);
        float pdf = 0.0f;
        OpenPBR_BsdfLobeType lobe = OpenPBR_BsdfLobeTypeNone;
        bool volumetric = false;
        bool transmissive = isHair;
        bool enteredVolume = false;
        OpenPBR_HomogeneousVolume nextVolume = volume;
        float bounceRoughness = 1.0f;
        bool last = false;

        if (isHair)
        {
            const UcrChiangHairPrepared hair = ucr_chiang_hair_prepare(slots, n, t, wo, minRoughness);
            float emissionWeight = 1.0f;
            if (ucr_feature_emitters && !primary && scatterPdf > 0.0f && ucr_luminance(hair.emission) > 0.0f)
            {
                const uint32_t offset = scene.instances[surface.instance].emitterOffset;
                if (offset != UCR_NO_EMITTER)
                {
                    const float pick = ucr_emitter_pick_pdf(picker, offset + surface.primitive, scatterPoint,
                                                            scatterNormal, scatterTwoSided);
                    const float lightPdf =
                        ucr_triangle_pdf(scene, surface.instance, surface.primitive, direction, segmentStart + hit.t);
                    emissionWeight = ucr_power_heuristic(scatterPdf, pick * lightPdf);
                }
            }
            radiance += ucr_clamp_indirect(throughput * hair.emission * emissionWeight, clampHere);
            if (bounce == params.maxBounces)
                last = true;
            else
            {
                if (params.infiniteLightCount + params.emitterCount > 0u)
                {
                    rng.dimension = bounceBase + 0u;
                    float pickPdf = 0.0f;
                    const UcrLightSample ls = ucr_sample_a_light(params, scene, textures, picker, surface.position, n,
                                                                 true, receiverMask, rng, pickPdf, shadowMask, lightEnd);
                    toLight = ls.direction;
                    lightDistance = ls.distance;
                    if (ls.pdf > 0.0f)
                    {
                        const ucr_float3 f = ucr_chiang_hair_eval(hair, toLight);
                        if (ucr_luminance(f) > 0.0f && ucr_luminance(ls.radiance) > 0.0f)
                        {
                            float w = 1.0f;
                            if (!ls.delta && shadowMask == UCR_LINK_ALL)
                                w = ucr_power_heuristic(pickPdf * ls.pdf, ucr_chiang_hair_pdf(hair, toLight));
                            lightContribution = throughput * f * ls.radiance * (w / (pickPdf * ls.pdf));
                        }
                    }
                }

                float r0, r1, r2;
                ucr_rng_at3(rng, bounceBase + 1u, r0, r1, r2);
                ucr_chiang_hair_sample(hair, ucr_make_float3(r0, r1, r2), wi, sampleWeight, pdf);
                lobe = OpenPBR_BsdfLobeTypeGlossy;
                bounceRoughness = clamp(sqrt(hair.v[0]), 0.0f, 1.0f);
            }
        }
        else
        {
            OpenPBR_ResolvedInputs inputs = ucr_resolve_openpbr(slots);
            // A volumetric surface is an interface between outside and inside, so it keeps its
            // outward normal and OpenPBR tells the sides apart. Other surfaces face the viewer.
            volumetric = ucr_feature_translucency && !inputs.geometry_thin_walled &&
                         (inputs.transmission_weight > 0.0f || inputs.subsurface_weight > 0.0f);
            transmissive = ucr_feature_translucency && (volumetric || inputs.transmission_weight > 0.0f ||
                           (inputs.geometry_thin_walled && inputs.subsurface_weight > 0.0f));
            const float side = volumetric && !surface.frontFacing ? -1.0f : 1.0f;

            const float handed =
                dot(cross(surface.shadingNormal, surface.tangent), surface.bitangent) < 0.0f ? -1.0f : 1.0f;
            inputs.geometry_basis = openpbr_make_basis(n * side, t, handed);
            ucr_float3 cn = ucr_slot_direction(slots, UCR_SLOT_GEOMETRY_COAT_NORMAL, n);
            if (dot(cn, surface.geometricNormal) < 0.0f)
                cn = -cn;
            if (dot(cn, wo) <= 1e-4f)
                cn = surface.geometricNormal;
            const ucr_float3 ct = ucr_slot_direction(slots, UCR_SLOT_GEOMETRY_COAT_TANGENT, t);
            inputs.geometry_coat_basis = openpbr_make_basis(cn * side, ct, handed);

            if (minRoughness > 0.0f)
            {
                inputs.specular_roughness = max(inputs.specular_roughness, minRoughness);
                inputs.coat_roughness = max(inputs.coat_roughness, minRoughness);
            }

            if (ucr_feature_wavelengths && !hasRgbWavelengths && openpbr_needs_rgb_wavelengths(inputs))
            {
                float wu0, wu1, wu2;
                ucr_rng_wavelengths(rng, wu0, wu1, wu2);
                rgbWavelengths = ucr_sample_rgb_wavelengths(wu0, wu1, wu2);
                hasRgbWavelengths = true;
            }
            const OpenPBR_PreparedBsdf prepared = openpbr_prepare(
                inputs, throughput, ucr_feature_wavelengths ? rgbWavelengths : OpenPBR_BaseRgbWavelengths_nm,
                OpenPBR_VacuumIor, wo);

            // Emission, weighted against next event estimation when it samples this triangle.
            float emissionWeight = 1.0f;
            if (ucr_feature_emitters && !primary && scatterPdf > 0.0f && ucr_luminance(prepared.emission) > 0.0f)
            {
                const uint32_t offset = scene.instances[surface.instance].emitterOffset;
                if (offset != UCR_NO_EMITTER)
                {
                    const float pick = ucr_emitter_pick_pdf(picker, offset + surface.primitive, scatterPoint,
                                                            scatterNormal, scatterTwoSided);
                    const float lightPdf =
                        ucr_triangle_pdf(scene, surface.instance, surface.primitive, direction, segmentStart + hit.t);
                    emissionWeight = ucr_power_heuristic(scatterPdf, pick * lightPdf);
                }
            }
            radiance += ucr_clamp_indirect(throughput * prepared.emission * emissionWeight, clampHere);
            if (bounce == params.maxBounces)
                last = true;
            else
            {
                // Next event estimation for one light; the shadow stage traces its ray.
                if (params.infiniteLightCount + params.emitterCount > 0u)
                {
                    rng.dimension = bounceBase + 0u;
                    float pickPdf;
                    const UcrLightSample ls = ucr_sample_a_light(params, scene, textures, picker, surface.position, n,
                                                                 transmissive, receiverMask, rng, pickPdf, shadowMask,
                                                                 lightEnd);
                    const float reciprocal = 1.0f / (pickPdf * ls.pdf);
                    toLight = ls.direction;
                    lightDistance = ls.distance;
                    if (ls.pdf > 0.0f && (transmissive || dot(toLight, surface.geometricNormal) > 0.0f))
                    {
                        const ucr_float3 f = openpbr_get_sum_of_diffuse_specular(openpbr_eval(prepared, toLight));
                        if (ucr_luminance(f) > 0.0f && ucr_luminance(ls.radiance) > 0.0f)
                        {
                            // A shadow-linked light only comes through here (ucr_lights_along_ray).
                            float w = 1.0f;
                            if (!ls.delta && shadowMask == UCR_LINK_ALL)
                                w = ucr_power_heuristic(pickPdf * ls.pdf, openpbr_pdf(prepared, toLight));
                            lightContribution = throughput * f * ls.radiance * (w * reciprocal);
                        }
                    }
                }

                // Continue the path.
                float r0, r1, r2;
                ucr_rng_at3(rng, bounceBase + 1u, r0, r1, r2);
                r0 = min(r0, 0.99999994f);
                OpenPBR_DiffuseSpecular scattered = openpbr_make_zero_diffuse_specular();
                openpbr_sample(prepared, ucr_make_float3(r0, r1, r2), wi, scattered, pdf, lobe);
                sampleWeight = openpbr_get_sum_of_diffuse_specular(scattered);
                enteredVolume = volumetric && pdf > 0.0f;
                if (enteredVolume)
                    nextVolume = prepared.volume;
                bounceRoughness = (lobe & (OpenPBR_BsdfLobeTypeDiffuse | OpenPBR_BsdfLobeTypeVolume)) != 0u ? 1.0f
                                  : (lobe & OpenPBR_BsdfLobeTypeSpecular) != 0u ? 0.0f
                                                                                 : inputs.specular_roughness;
            }
        }
        if (last)
            break;

        if (ucr_luminance(lightContribution) > 0.0f)
        {
            const bool above = dot(toLight, surface.geometricNormal) > 0.0f;
            const ucr_float3 shadowOrigin =
                isHair ? ucr_hair_exit_origin(surface, toLight)
                       : ucr_offset_origin(surface.position, above ? surface.geometricNormal : -surface.geometricNormal);
            ucr_wf_store3(shadow.origin, shadowOrigin);
            ucr_wf_store3(shadow.direction, toLight);
            ucr_wf_store3(shadow.contribution, lightContribution);
            shadow.tMax = lightDistance >= UCR_LIGHT_INFINITE ? UCR_RAY_FAR : lightDistance * 0.999f;
            shadow.clampLimit = bounce >= 1u ? params.clampIndirect : 0.0f;
            shadow.mask = shadowMask;
            shadowed = true;
        }

        if (!(pdf > 0.0f))
            break;
        throughput *= sampleWeight;
        // A delta lobe's direction cannot be sampled by next event estimation.
        scatterPdf = (lobe & OpenPBR_BsdfLobeTypeSpecular) != 0u ? 0.0f : pdf;
        if (params.glossyFilter > 0.0f)
            minRoughness = max(minRoughness, params.glossyFilter * bounceRoughness);

        const bool through = dot(wi, surface.geometricNormal) < 0.0f;
        if (through && !transmissive)
            break;
        if (volumetric)
        {
            // Inside after this event: refracted in from outside, or reflected back inside.
            const bool inside = surface.frontFacing ? through : !through;
            inVolume = inside;
            volume = inside ? nextVolume : openpbr_make_empty_volume();
        }

        // Russian roulette from the third bounce on.
        if (bounce >= 2u)
        {
            const float survive = clamp(max(max(throughput.x, throughput.y), throughput.z), 0.05f, 1.0f);
            if (ucr_rng_at(rng, bounceBase + 2u) >= survive)
                break;
            throughput *= 1.0f / survive;
        }

        origin = isHair ? ucr_hair_exit_origin(surface, wi)
                        : ucr_offset_origin(surface.position,
                                            through ? -surface.geometricNormal : surface.geometricNormal);
        scatterPoint = surface.position;
        scatterNormal = n;
        scatterTwoSided = transmissive;
        scatterMask = receiverMask;
        segmentStart = 0.0f;
        direction = wi;
        coneWidth = hitConeRadius;
        coneSpread = min(coneSpread + 0.5f * bounceRoughness, 1.0f);
        primary = false;
        ++bounce;
        outcome = UCR_WF_CONTINUE;
    } while (false);

    // The megakernel's loop ends where the bounces do.
    if (outcome == UCR_WF_CONTINUE && bounce > params.maxBounces)
        outcome = UCR_WF_END;

    ucr_wf_store3(path.origin, origin);
    ucr_wf_store3(path.direction, direction);
    ucr_wf_store3(path.throughput, throughput);
    ucr_wf_store3(path.radiance, radiance);
    ucr_wf_store3(path.scatterPoint, scatterPoint);
    ucr_wf_store3(path.scatterNormal, scatterNormal);
    ucr_wf_store3(medium.wavelengths, rgbWavelengths);
    ucr_wf_store3(medium.volumeExtinction, volume.extinction_coefficient);
    ucr_wf_store3(medium.volumeAlbedo, volume.albedo);
    medium.volumeAnisotropy = volume.anisotropy;
    path.segmentStart = segmentStart;
    path.scatterPdf = scatterPdf;
    path.minRoughness = minRoughness;
    path.coneWidth = coneWidth;
    path.coneSpread = coneSpread;
    path.bounce = bounce;
    path.passThrough = passThrough;
    path.scatterMask = scatterMask;
    path.flags = (primary ? UCR_WF_PRIMARY : 0u) | (inVolume ? UCR_WF_IN_VOLUME : 0u) |
                 (scatterTwoSided ? UCR_WF_TWO_SIDED : 0u) | (hasRgbWavelengths ? UCR_WF_WAVELENGTHS : 0u) |
                 (first ? UCR_WF_FIRST : 0u);
    return outcome;
}

// Shadow: what of a shadow ray's light gets to its path, clamped as ucr_path_trace clamps it.
template <typename Tracer, typename Textures>
ucr_device_fn ucr_float3 ucr_wf_shadow(ucr_constant UcrFrameParams& params, UcrSceneView scene,
                                       ucr_private Tracer& tracer, ucr_private Textures& textures,
                                       UcrWavefrontShadow shadow)
{
    const ucr_float3 origin = ucr_make_float3(shadow.origin[0], shadow.origin[1], shadow.origin[2]);
    const ucr_float3 direction = ucr_make_float3(shadow.direction[0], shadow.direction[1], shadow.direction[2]);
    const float clear =
        ucr_shadow_transmittance(params, scene, tracer, textures, origin, direction, shadow.tMax, shadow.mask);
    const ucr_float3 reached =
        ucr_make_float3(shadow.contribution[0], shadow.contribution[1], shadow.contribution[2]) * clear;
    return reached * ucr_clamp_indirect_scale(reached, shadow.clampLimit);
}

// Whether a pixel takes a sample in this frame (ucr_film_pixel leaves pixels that stopped alone).
ucr_device_fn bool ucr_wf_samples(ucr_constant UcrFrameParams& params, UcrFilm film, uint32_t pixel)
{
    return params.sampleIndex == 0u || (film.pixelCount[pixel] & UCR_PIXEL_STOPPED) == 0u;
}

// Film: a finished path's sample into its pixel, as ucr_film_pixel adds one. The frame's samples
// are params.sampleIndex alone (the host runs a wave of paths a sample).
ucr_device_fn void ucr_wf_film(ucr_constant UcrFrameParams& params, UcrFilm film, uint32_t pixel,
                               UcrWavefrontPath path)
{
    if (!ucr_wf_samples(params, film, pixel))
        return;
    const uint32_t counted = params.sampleIndex == 0u ? 0u : film.pixelCount[pixel];
    if (film.cascades && params.sampleIndex == 0u)
        for (uint32_t k = 0; k < UCR_FIREFLY_CASCADES; ++k)
            film.cascades[pixel * UCR_FIREFLY_CASCADES + k] = ucr_make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    ucr_float3 l = ucr_make_float3(path.radiance[0], path.radiance[1], path.radiance[2]);
    // A sample that is not finite would ruin the pixel for good.
    if (!ucr_is_finite(l))
        l = ucr_make_float3(0.0f, 0.0f, 0.0f);
    if (film.cascades)
        ucr_firefly_splat(film.cascades + pixel * UCR_FIREFLY_CASCADES, l);

    const bool restart = params.sampleIndex == 0u;
    const ucr_float4 nothing = ucr_make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const ucr_float4 total = (restart ? nothing : film.accum[pixel]) + ucr_make_float4(l.x, l.y, l.z, path.alpha);
    film.accum[pixel] = total;
    if (params.noiseThreshold > 0.0f)
    {
        const float doubled = (params.sampleIndex & 1u) != 0u ? 2.0f : 0.0f;
        film.accumHalf[pixel] =
            (restart ? nothing : film.accumHalf[pixel]) + ucr_make_float4(l.x * doubled, l.y * doubled, l.z * doubled, 0.0f);
    }
    const uint32_t samples = (counted & UCR_PIXEL_COUNT_MASK) + 1u;
    film.pixelCount[pixel] = samples;
    film.color[pixel] = total / float(samples);
}

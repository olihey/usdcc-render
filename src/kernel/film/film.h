// The film: one pixel's samples of a frame, and adaptive sampling's two passes. Every backend runs
// these for each pixel; rows are bottom-up.
#pragma once

#include "kernel/film/adaptive.h"
#include "kernel/film/aov.h"
#include "kernel/film/film_types.h"
#include "kernel/integrator/path_trace.h"

// Logarithmic energy cascades for asymptotically unbiased firefly re-weighting (Zirr et al. 2018):
// UCR_FIREFLY_CASCADES high-energy tiers above luminance 1 (base 4).
// Tier 0 (luminance <= 1) is implicit in accum - sum(cascades) and never attenuated.
ucr_device_fn void ucr_firefly_splat(ucr_global ucr_float4* c, ucr_float3 l)
{
    const float lum = ucr_luminance(l);
    if (!(lum > 1.0f))
        return;
    const float level = min(log2(lum) * 0.5f, float(UCR_FIREFLY_CASCADES));
    const uint32_t lo = uint32_t(floor(level));
    const float t = level - float(lo);
    if (lo == 0u)
    {
        c[0] = c[0] + ucr_make_float4(l.x * t, l.y * t, l.z * t, t);
    }
    else if (lo < UCR_FIREFLY_CASCADES)
    {
        const float w0 = 1.0f - t;
        c[lo - 1u] = c[lo - 1u] + ucr_make_float4(l.x * w0, l.y * w0, l.z * w0, w0);
        c[lo] = c[lo] + ucr_make_float4(l.x * t, l.y * t, l.z * t, t);
    }
    else
    {
        c[UCR_FIREFLY_CASCADES - 1u] = c[UCR_FIREFLY_CASCADES - 1u] + ucr_make_float4(l.x, l.y, l.z, 1.0f);
    }
}

// Whether the camera may have a lens (UCR_FEATURE_LENS).
#ifndef ucr_feature_lens
#define ucr_feature_lens true
#endif
// Whether a call traces one path, whatever its frame says: for kernels that are launched for each sample.
// A loop around the path, which the second path of an open lens needs too, cost the kernels OptiX compiles
// up to a third of a sample, also where it ran once.
#ifndef ucr_film_one_path
#define ucr_film_one_path false
#endif

// The samples params.sampleIndex and on of a pixel, added to the film. With together, a call is one of
// several at once: it traces the sample that is ahead further on and leaves it there, in the ahead-th of as
// many images one after another, for ucr_film_resolve.
template <typename Tracer, typename Textures>
ucr_device_fn void ucr_film_pixel(ucr_constant UcrFrameParams& params, UcrSceneView scene, ucr_private Tracer& tracer,
                                  ucr_private Textures& textures, ucr_private UcrAovPixel& aov, UcrFilm film,
                                  uint32_t x, uint32_t y, uint32_t ahead = 0u,
                                  ucr_global ucr_float4* together = nullptr)
{
    const uint32_t pixel = y * params.width + x;
    // A pixel adaptive sampling has stopped keeps its value.
    const uint32_t counted = params.sampleIndex == 0 ? 0u : film.pixelCount[pixel];
    if ((counted & UCR_PIXEL_STOPPED) != 0u)
        return;

    // Prior-sample pixel luminance estimate for adjoint-driven Russian roulette (independent of
    // every sample drawn in this dispatch, preserving unbiasedness).
    const uint32_t prevSamples = counted & UCR_PIXEL_COUNT_MASK;
    float pixelEstimate = 0.0f;
    if (ucr_feature_guiding && prevSamples >= 8u)
    {
        const ucr_float4 prev = film.accum[pixel];
        // The film is exposed, what a path carries is not.
        pixelEstimate =
            ucr_luminance(ucr_make_float3(prev.x, prev.y, prev.z)) / (float(prevSamples) * params.exposure);
    }
    if (film.cascades && params.sampleIndex == 0u)
        for (uint32_t k = 0; k < UCR_FIREFLY_CASCADES; ++k)
            film.cascades[pixel * UCR_FIREFLY_CASCADES + k] = ucr_make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    ucr_float3 sum = ucr_make_float3(0.0f, 0.0f, 0.0f);
    ucr_float3 halfSum = ucr_make_float3(0.0f, 0.0f, 0.0f);
    float alpha = 0.0f;
    // Depth and ids are those of the pixel's centre, through the lens's. With an open lens a path is
    // traced for them alone: in the image it would be a sharp copy over the blurred one.
    const bool lens = ucr_feature_lens && ucr_has_lens(params);
    // The second of a sample's two dispatches (kernel/integrator/survivors.h) goes on with the path
    // of the sample itself: the one for depth and ids was the first's.
    const bool rest = ucr_ablated(UCR_SURVIVORS_REST);
    // And where a call is one path, that one is a call of its own (UCR_FRAME_LENS_CENTRE).
    bool guided = lens && (rest || (ucr_film_one_path && (params.flags & UCR_FRAME_LENS_CENTRE) == 0u));
    for (uint32_t s = 0; s < (ucr_film_one_path ? 1u : params.samplesPerPixel);)
    {
        const uint32_t sample = params.sampleIndex + ahead + s;
        UcrRng rng = ucr_rng_init(x + params.pixelOffsetX, y + params.pixelOffsetY, sample, params.seed, scene.blueNoise);
        // The first sample goes through the pixel centre, so depth and ids are stable.
        const bool first = sample == 0 && !guided;
        if (ucr_feature_aovs && first && !rest)
            aov.clear();
        float jx, jy;
        ucr_rng_next2(rng, jx, jy);
        if (first)
            jx = jy = 0.5f;
        ucr_float3 origin;
        ucr_float3 direction;
        // That one also shows the frame's own moment. The time is all of the scene that a sample
        // changes: what a called function is given for the scene counts on it (path_trace.h).
        if (ucr_feature_motion || params.cameraKeys > 1u)
            scene.time = tracer.time = first ? params.frameTime : ucr_rng_time(rng);
        float lx = 0.0f, ly = 0.0f;
        if (lens && !first)
        {
            float u, v;
            ucr_rng_lens(rng, u, v);
            ucr_lens_point(u, v, lx, ly);
        }
        ucr_camera_ray(params, float(x) + jx, float(y) + jy, scene.time, lx, ly, origin, direction);
        const UcrRayDiff rayDiff =
            ucr_camera_ray_diff(params, float(x) + jx, float(y) + jy, scene.time, lx, ly, origin, direction);

        UcrPrimaryAovs aovs;
        aovs.alpha = 0.0f;
        aovs.film = &film;
        aovs.pixel = pixel;
        aovs.depth = 1.0f;
        aovs.primId = -1;
        aovs.instanceId = -1;
        aovs.elementId = -1;
        aovs.mayGather = !(first && lens);
        aovs.gathered = false;
        if (first && !rest)
            ucr_write_first_hit(aovs, 1.0f, -1, -1, -1);  // until something is hit
        ucr_float3 l = ucr_path_trace(params, scene, tracer, textures, origin, direction, rng, first, aovs, aov,
                                      pixelEstimate, rayDiff);
        if (first && lens)
        {
            if (ucr_feature_aovs)
                aov.clearAverages();
            if (ucr_film_one_path)
                return;
            guided = true;
            continue;
        }
        // Left for the second dispatch, which writes the pixel when the path has ended.
        if (ucr_ablated(UCR_SURVIVORS_LIST) && aovs.gathered)
            return;
        // The film has the image as the camera exposes it: the cascades below and the noise that
        // stops a pixel are of what is seen.
        l = l * params.exposure;
        // A sample that is not finite would ruin the pixel for good.
        if (!ucr_is_finite(l))
            l = ucr_make_float3(0.0f, 0.0f, 0.0f);
        if (together)
        {
            together[size_t(ahead) * (params.width * params.height) + pixel] =
                ucr_make_float4(l.x, l.y, l.z, aovs.alpha);
            return;
        }
        if (film.cascades)
            ucr_firefly_splat(film.cascades + pixel * UCR_FIREFLY_CASCADES, l);
        sum += l;
        if ((sample & 1u) != 0u)
            halfSum += 2.0f * l;
        alpha += aovs.alpha;
        if (ucr_feature_aovs)
            aov.endPath(aovs.alpha);
        ++s;
    }

    // The accumulator keeps alpha in w; each pixel is divided by its own sample count.
    const bool restart = params.sampleIndex == 0;
    const ucr_float4 nothing = ucr_make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const ucr_float4 total = (restart ? nothing : film.accum[pixel]) + ucr_make_float4(sum.x, sum.y, sum.z, alpha);
    film.accum[pixel] = total;
    if (params.noiseThreshold > 0.0f)
        film.accumHalf[pixel] =
            (restart ? nothing : film.accumHalf[pixel]) + ucr_make_float4(halfSum.x, halfSum.y, halfSum.z, 0.0f);
    const uint32_t samples = (counted & UCR_PIXEL_COUNT_MASK) + params.samplesPerPixel;
    film.pixelCount[pixel] = samples;
    film.color[pixel] = total / float(samples);
    if (params.debugView == UCR_DEBUG_VIEW_SAMPLE_COUNT)
    {
        const float share = float(samples) / float(max(params.maxSamples, 1u));
        film.color[pixel] = ucr_make_float4(share, share, share, 1.0f);
    }
}

// The samples that calls of ucr_film_pixel left in together, samples of them, added to the film in their
// order: the film is the same, to the bit, as if they had been taken one after another.
ucr_device_fn void ucr_film_resolve(ucr_constant UcrFrameParams& params, UcrFilm film,
                                    ucr_global const ucr_float4* together, uint32_t samples, uint32_t x, uint32_t y)
{
    const uint32_t pixel = y * params.width + x;
    const bool restart = params.sampleIndex == 0u;
    const uint32_t counted = restart ? 0u : film.pixelCount[pixel];
    if ((counted & UCR_PIXEL_STOPPED) != 0u)
        return;
    const bool halves = params.noiseThreshold > 0.0f;
    const ucr_float4 nothing = ucr_make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    ucr_float4 total = restart ? nothing : film.accum[pixel];
    ucr_float4 halfSum = restart || !halves ? nothing : film.accumHalf[pixel];
    for (uint32_t s = 0; s < samples; ++s)
    {
        const ucr_float4 l = together[size_t(s) * (params.width * params.height) + pixel];
        total = total + l;
        if (((params.sampleIndex + s) & 1u) != 0u)
            halfSum = halfSum + ucr_make_float4(2.0f * l.x, 2.0f * l.y, 2.0f * l.z, 0.0f);
    }
    film.accum[pixel] = total;
    if (halves)
        film.accumHalf[pixel] = halfSum;
    const uint32_t count = (counted & UCR_PIXEL_COUNT_MASK) + samples;
    film.pixelCount[pixel] = count;
    film.color[pixel] = total / float(count);
}

// Adaptive sampling, first pass: whether a pixel's own error is below the threshold.
ucr_device_fn bool ucr_pixel_below(ucr_constant UcrFrameParams& params, ucr_float4 sum, ucr_float4 halfSum,
                                   uint32_t counted)
{
    const uint32_t samples = counted & UCR_PIXEL_COUNT_MASK;
    if ((counted & UCR_PIXEL_STOPPED) != 0u)
        return true;
    return samples >= params.minSamples && (samples & 1u) == 0u &&
           ucr_adaptive_error(ucr_make_float3(sum.x, sum.y, sum.z), ucr_make_float3(halfSum.x, halfSum.y, halfSum.z),
                              float(samples)) < params.noiseThreshold;
}

// Second pass: a pixel stops when its neighbours are all below the threshold, whatever its own
// error (kernel/film/adaptive.h says why).
ucr_device_fn bool ucr_pixel_stops(ucr_constant UcrFrameParams& params, ucr_global const uint8_t* below, uint32_t px,
                                   uint32_t py)
{
    // A film of one pixel has only its own to go by.
    bool stop = params.width * params.height > 1u || below[py * params.width + px] != 0;
    const int reach = UCR_ADAPTIVE_REACH;
    for (int dy = -reach; dy <= reach && stop; ++dy)
        for (int dx = -reach; dx <= reach && stop; ++dx)
        {
            const int x = int(px) + dx, y = int(py) + dy;
            if ((dx != 0 || dy != 0) && x >= 0 && y >= 0 && x < int(params.width) && y < int(params.height))
                stop = below[uint32_t(y) * params.width + uint32_t(x)] != 0;
        }
    return stop;
}

// Re-weights high-energy firefly cascades by 5x5 neighbourhood hit corroboration (Zirr et al. 2018).
// Isolated rare outliers are suppressed quadratically; corroborated bright features immediately keep
// full energy, and every tier converges to weight 1 as sample count grows (asymptotically unbiased).
ucr_device_fn void ucr_reweight_pixel(ucr_constant UcrFrameParams& params,
                                      ucr_global const ucr_float4* accum,
                                      ucr_global const uint32_t* pixelCount,
                                      ucr_global const ucr_float4* cascades,
                                      ucr_global ucr_float4* color,
                                      uint32_t px, uint32_t py)
{
    const uint32_t pixel = py * params.width + px;
    const uint32_t samples = max(pixelCount[pixel] & UCR_PIXEL_COUNT_MASK, 1u);
    const ucr_float4 total = accum[pixel];
    ucr_float3 hiSum = ucr_make_float3(0.0f, 0.0f, 0.0f);
    ucr_float4 mine[UCR_FIREFLY_CASCADES];
    for (uint32_t k = 0; k < UCR_FIREFLY_CASCADES; ++k)
    {
        mine[k] = cascades[pixel * UCR_FIREFLY_CASCADES + k];
        hiSum += ucr_make_float3(mine[k].x, mine[k].y, mine[k].z);
    }
    if (!(hiSum.x + hiSum.y + hiSum.z > 0.0f))
    {
        color[pixel] = total / float(samples);
        return;
    }
    float hits[UCR_FIREFLY_CASCADES];
    for (uint32_t k = 0; k < UCR_FIREFLY_CASCADES; ++k)
        hits[k] = 0.0f;
    const int x0 = max(0, int(px) - 2), x1 = min(int(params.width) - 1, int(px) + 2);
    const int y0 = max(0, int(py) - 2), y1 = min(int(params.height) - 1, int(py) + 2);
    for (int y = y0; y <= y1; ++y)
        for (int x = x0; x <= x1; ++x)
        {
            ucr_global const ucr_float4* nb =
                cascades + (uint32_t(y) * params.width + uint32_t(x)) * UCR_FIREFLY_CASCADES;
            for (uint32_t k = 0; k < UCR_FIREFLY_CASCADES; ++k)
                hits[k] += nb[k].w;
        }
    for (int k = int(UCR_FIREFLY_CASCADES) - 2; k >= 0; --k)
        hits[k] += hits[k + 1];
    ucr_float3 resolved = ucr_make_float3(max(total.x - hiSum.x, 0.0f),
                                          max(total.y - hiSum.y, 0.0f),
                                          max(total.z - hiSum.z, 0.0f));
    for (uint32_t k = 0; k < UCR_FIREFLY_CASCADES; ++k)
    {
        const float req = 6.0f + 2.0f * float(k);
        const float r = clamp(hits[k] / req, 0.0f, 1.0f);
        const float w = r * r;
        resolved += ucr_make_float3(mine[k].x, mine[k].y, mine[k].z) * w;
    }
    const float inv = 1.0f / float(samples);
    color[pixel] = ucr_make_float4(resolved.x * inv, resolved.y * inv, resolved.z * inv, total.w * inv);
}

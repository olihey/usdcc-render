// The film: one pixel's samples of a frame, and adaptive sampling's two passes. Every backend runs
// these for each pixel; rows are bottom-up.
#pragma once

#include "kernel/film/adaptive.h"
#include "kernel/film/aov.h"
#include "kernel/integrator/path_trace.h"

struct UcrFilm
{
    ucr_global ucr_float4* accum;      // sums, coverage in w
    ucr_global ucr_float4* accumHalf;  // of every second sample, doubled
    ucr_global ucr_float4* color;
    ucr_global float* depth;
    ucr_global int32_t* primId;
    ucr_global int32_t* instanceId;
    ucr_global int32_t* elementId;
    ucr_global uint32_t* pixelCount;
};

template <typename Tracer, typename Textures>
ucr_device_fn void ucr_film_pixel(ucr_constant UcrFrameParams& params, UcrSceneView scene, ucr_private Tracer& tracer,
                                  ucr_private Textures& textures, ucr_private UcrAovPixel& aov, UcrFilm film,
                                  uint32_t x, uint32_t y)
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
    if (prevSamples >= 8u)
    {
        const ucr_float4 prev = film.accum[pixel];
        pixelEstimate = ucr_luminance(ucr_make_float3(prev.x, prev.y, prev.z)) / float(prevSamples);
    }

    ucr_float3 sum = ucr_make_float3(0.0f, 0.0f, 0.0f);
    ucr_float3 halfSum = ucr_make_float3(0.0f, 0.0f, 0.0f);
    float alpha = 0.0f;
    // Depth and ids are those of the pixel's centre, through the lens's. With an open lens a path is
    // traced for them alone: in the image it would be a sharp copy over the blurred one.
    const bool lens = ucr_has_lens(params);
    bool guided = false;
    for (uint32_t s = 0; s < params.samplesPerPixel;)
    {
        const uint32_t sample = params.sampleIndex + s;
        UcrRng rng = ucr_rng_init(x + params.pixelOffsetX, y + params.pixelOffsetY, sample, params.seed, scene.blueNoise);
        // The first sample goes through the pixel centre, so depth and ids are stable.
        const bool first = sample == 0 && !guided;
        if (ucr_feature_aovs && first)
            aov.clear();
        float jx, jy;
        ucr_rng_next2(rng, jx, jy);
        if (first)
            jx = jy = 0.5f;
        ucr_float3 origin;
        ucr_float3 direction;
        // That one also shows the frame's own moment.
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

        UcrPrimaryAovs aovs;
        aovs.alpha = 0.0f;
        aovs.depth = 1.0f;
        aovs.primId = -1;
        aovs.instanceId = -1;
        aovs.elementId = -1;
        ucr_float3 l =
            ucr_path_trace(params, scene, tracer, textures, origin, direction, rng, first, aovs, aov, pixelEstimate);
        if (first)
        {
            film.depth[pixel] = aovs.depth;
            film.primId[pixel] = aovs.primId;
            film.instanceId[pixel] = aovs.instanceId;
            film.elementId[pixel] = aovs.elementId;
        }
        if (first && lens)
        {
            if (ucr_feature_aovs)
                aov.clearAverages();
            guided = true;
            continue;
        }
        // A sample that is not finite would ruin the pixel for good.
        if (!ucr_is_finite(l))
            l = ucr_make_float3(0.0f, 0.0f, 0.0f);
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

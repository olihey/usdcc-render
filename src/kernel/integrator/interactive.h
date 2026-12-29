// A pixel of an interactive frame (docs/ARCHITECTURE.md §11): one sample at a lower resolution, with
// what a denoising upscaler needs besides colour. Every backend traces it with this code: Metal
// hands it to MetalFX, OptiX to its temporal denoiser, and the CPU, which has no denoiser, only
// to tests (tests/parity_test.cpp compares what all of them trace).
#pragma once

#include "kernel/integrator/interactive_types.h"
#include "kernel/integrator/path_trace.h"

struct UcrInteractiveSample
{
    ucr_float4 color;     // scene-linear, below half's largest; alpha
    float depth;          // clip space mapped to [0, 1]; 1 where nothing is hit
    float motionX;        // from here to where the point was in the frame before, in traced pixels,
    float motionY;        // y up as the film's rows go
    ucr_float3 normal;    // world space
    ucr_float3 diffuseAlbedo;
    ucr_float3 specularAlbedo;
    float roughness;
    float hitDistance;  // how far what the first surface reflects is; 0 if it scatters
    float noiseFree;    // 1 where one sample shows all there is
    int32_t primId;
    int32_t instanceId;
    int32_t elementId;
};

// Where a point of an instance was in the last frame: in the instance's place then, if the same prim is
// still at that index, or else where it is now.
ucr_device_fn ucr_float3 ucr_point_before(ucr_constant UcrFrameParams& params, ucr_in(UcrSceneView) scene,
                                          ucr_global const UcrInstanceGpu* previousInstances, uint32_t instance,
                                          ucr_float3 objectPosition, ucr_float3 position)
{
    if (instance >= params.previousInstanceCount)
        return position;
    const UcrInstanceGpu now = scene.instances[instance], then = previousInstances[instance];
    return now.primId == then.primId && now.instanceId == then.instanceId ? ucr_instance_point(then, objectPosition)
                                                                          : position;
}

template <typename Tracer, typename Textures>
ucr_device_fn UcrInteractiveSample ucr_interactive_pixel(ucr_constant UcrFrameParams& params,
                                                         ucr_in(UcrSceneView) scene,
                                                         ucr_private Tracer& tracer, ucr_private Textures& textures,
                                                         ucr_private UcrAovPixel& aov,
                                                         ucr_global const UcrInstanceGpu* previousInstances,
                                                         uint32_t x, uint32_t y)
{
    UcrRng rng = ucr_rng_init(x, y, params.sampleIndex, params.seed);
    // The film's jitter: drawn either way, so that the dimensions after it are the film's. Where a
    // frame has no jitter of its own (UCR_FRAME_PIXEL_JITTER), each pixel takes it.
    float jx, jy;
    ucr_rng_next2(rng, jx, jy);
    if ((params.flags & UCR_FRAME_PIXEL_JITTER) == 0u)
    {
        jx = 0.5f + params.jitter[0];
        jy = 0.5f + params.jitter[1];
    }
    // Through the lens's centre: one sample of a wide lens is more noise than a denoiser takes out.
    const float px = float(x) + jx;
    const float py = float(y) + jy;
    ucr_float3 origin, direction;
    ucr_camera_ray(params, px, py, params.frameTime, 0.0f, 0.0f, origin, direction);
    const UcrRayDiff rayDiff = ucr_camera_ray_diff(params, px, py, params.frameTime, 0.0f, 0.0f, origin, direction);
    UcrPrimaryAovs aovs;
    aovs.alpha = 0.0f;
    aovs.mayGather = aovs.gathered = false;
    aovs.film = nullptr;
    aovs.pixel = 0u;
    aovs.depth = 1.0f;
    aovs.primId = aovs.instanceId = aovs.elementId = -1;
    aovs.position = aovs.objectPosition = origin + direction * 1e6f;
    aovs.instance = UCR_NO_EMITTER;
    aovs.normal = -direction;
    aovs.diffuseAlbedo = ucr_make_float3(1.0f, 1.0f, 1.0f);
    aovs.specularAlbedo = ucr_make_float3(0.0f, 0.0f, 0.0f);
    aovs.roughness = 1.0f;
    aovs.specularHitDistance = 0.0f;
    aovs.noiseFree = 1.0f;
    aovs.mirror = aovs.mirrored = false;
    ucr_float3 l = ucr_path_trace(params, scene, tracer, textures, origin, direction, rng, true, aovs, aov, 0.0f, rayDiff);
    l = l * params.exposure;
    if (!ucr_is_finite(l))
        l = ucr_make_float3(0.0f, 0.0f, 0.0f);

    ucr_float3 point = aovs.position;
    ucr_float3 before = ucr_point_before(params, scene, previousInstances, aovs.instance, aovs.objectPosition, point);
    if (aovs.mirrored)
    {
        // What a mirror shows moves as its image behind the mirror does.
        const ucr_float3 n = aovs.mirrorNormal, seen = aovs.mirroredPosition;
        const ucr_float3 seenBefore =
            ucr_point_before(params, scene, previousInstances, aovs.mirroredInstance, aovs.mirroredObjectPosition, seen);
        before = seenBefore - n * (2.0f * dot(seenBefore - before, n));
        point = seen - n * (2.0f * dot(seen - point, n));
    }
    float w = 1.0f, beforeW = 1.0f;
    const ucr_float3 clip = ucr_transform_point_rows(params.worldToClip, point, w);
    const ucr_float3 beforeClip = ucr_transform_point_rows(params.previousWorldToClip, before, beforeW);
    float motionX = (beforeClip.x - clip.x) / params.ndcScale[0];
    float motionY = (beforeClip.y - clip.y) / params.ndcScale[1];
    if (!(beforeW > 0.0f) || !ucr_is_finite(ucr_make_float3(motionX, motionY, 0.0f)))
        motionX = motionY = 0.0f;

    UcrInteractiveSample s;
    const float largest = 60000.0f;
    s.color = ucr_make_float4(min(l.x, largest), min(l.y, largest), min(l.z, largest), aovs.alpha);
    s.depth = aovs.depth;
    s.motionX = motionX;
    s.motionY = motionY;
    s.normal = aovs.normal;
    s.diffuseAlbedo = aovs.diffuseAlbedo;
    s.specularAlbedo = aovs.specularAlbedo;
    s.roughness = aovs.roughness;
    s.hitDistance = max(aovs.specularHitDistance, 0.0f);
    s.noiseFree = aovs.noiseFree;
    s.primId = aovs.primId;
    s.instanceId = aovs.instanceId;
    s.elementId = aovs.elementId;
    return s;
}

ucr_device_fn void ucr_interactive_capture(ucr_global UcrInteractiveCapture* to, UcrInteractiveSample s)
{
    to->color[0] = s.color.x;
    to->color[1] = s.color.y;
    to->color[2] = s.color.z;
    to->color[3] = s.color.w;
    to->depth = s.depth;
    to->motion[0] = s.motionX;
    to->motion[1] = s.motionY;
    to->normal[0] = s.normal.x;
    to->normal[1] = s.normal.y;
    to->normal[2] = s.normal.z;
    to->diffuseAlbedo[0] = s.diffuseAlbedo.x;
    to->diffuseAlbedo[1] = s.diffuseAlbedo.y;
    to->diffuseAlbedo[2] = s.diffuseAlbedo.z;
    to->specularAlbedo[0] = s.specularAlbedo.x;
    to->specularAlbedo[1] = s.specularAlbedo.y;
    to->specularAlbedo[2] = s.specularAlbedo.z;
    to->roughness = s.roughness;
    to->hitDistance = s.hitDistance;
    to->noiseFree = s.noiseFree;
    to->primId = s.primId;
    to->instanceId = s.instanceId;
    to->elementId = s.elementId;
}
